"""Thin preference facade over native AnnData."""
import sys
from copy import deepcopy
import anndata as ad
import pandas as pd
from sctidy.core.single_cell import _shared_copy, _validate
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._threads import single_threaded
from sctidy.core import _native
from sctidy.core import _registry
from sctidy.core._pandas_methods import register as _register_pandas_methods


def _record(a):
    return _registry.root(a, strict=True)


def _mapping(record, key):
    value = record.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f'uns[sctidy][{key!r}] must be a mapping')
    return value


_REPR_ITEMS = 8


def _names(values):
    values = [str(v) for v in values]
    shown = ', '.join(values[:_REPR_ITEMS])
    if len(values) > _REPR_ITEMS:
        shown += f', ... (+{len(values) - _REPR_ITEMS})'
    return shown or '-'


def _summary_rows(adata):
    """Compact (label, text) rows for repr; never raises on malformed metadata."""
    rows = []
    try:
        record = _registry.root(adata)
        record = record if isinstance(record, dict) else {}
        rows.append(('metadata', _names(adata.obs.columns)))
        rows.append(('layers', _names(adata.layers.keys())))
        rows.append(('reductions', _names(
            f'{k} ({v.shape[1]})' if getattr(v, 'ndim', 0) == 2 else k for k, v in adata.obsm.items())))
        clusters = record.get('cluster_columns', {})
        if isinstance(clusters, dict) and clusters:
            rows.append(('clusters', _names(clusters)))
        sources = record.get('sources', {})
        if isinstance(sources, dict) and sources:
            rows.append(('sources', _names(sources)))
        defaults = record.get('defaults', {})
        if isinstance(defaults, dict) and defaults:
            rows.append(('defaults', _names(f'{k}={v!r}' for k, v in defaults.items())))
        history = record.get('history', {})
        if isinstance(history, dict) and history:
            steps = sorted((k for k in history if isinstance(k, str) and k.isdigit()), key=int)
            last = [f"{k} {history[k].get('function', '?') if isinstance(history[k], dict) else '?'}"
                    for k in steps[-3:]]
            rows.append((f'history ({len(steps)} steps)', '; '.join(last) or '-'))
    except Exception as exc:  # repr must not fail on unexpected metadata
        rows.append(('summary', f'unavailable ({type(exc).__name__})'))
    return [(label, text if len(text) <= 400 else text[:397] + '...') for label, text in rows]


_register_pandas_methods()   # df.peek() once sctidy_object is in use
from sctidy.core._h5ad_io import register as _register_h5ad_io
_register_h5ad_io()          # sctidy_dict in uns writable by anndata's h5ad/zarr writers


class sctidy_object:
    """Wraps an in-memory ``AnnData`` (backed AnnData is rejected; call ``.to_memory()`` first). By
    default the wrapper shares the AnnData object; analysis methods follow the module contracts
    (most return a new object unless ``inplace=True``). ``obj['col']`` returns a detached obs
    column ``Series``.

    Properties: ``adata`` (the wrapped AnnData), ``meta`` / ``metadata`` (obs), ``features`` (var),
    ``idents`` (categorical copy of the registered active identity column), ``type`` (the class
    name ``'sctidy_object'``).

    AnnData attributes are forwarded to the wrapped object, so AnnData-style code keeps working:
    ``X``, ``obs``, ``var``, ``layers``, ``obsm``, ``varm``, ``obsp``, ``varp``, ``uns``, ``raw``,
    ``obs_names`` and ``var_names`` (read and assign), and ``n_obs``, ``n_vars``, ``shape`` and
    ``is_view`` (read only). They read and write the shared AnnData directly (no copy, no
    re-validation). ``copy()`` and ``write_h5ad(filename, **kwargs)`` behave as on AnnData. ``obj[...]`` stays a metadata column lookup (use ``subset`` or
    ``obj.adata[...]`` to slice), and functions that check ``isinstance(x, AnnData)`` (e.g.
    Scanpy) still need ``obj.adata``.

    Native AnnData/Scanpy work: ``obj.adata`` is the wrapped AnnData itself, so in-place edits
    (``sc.pp.scale(obj.adata)``) stay in ``obj`` and later scTidy calls continue from them. Its
    matrices are writable from user code; a matrix still shared with another scTidy object is
    copied first, so the edit never reaches that object. Edits made this way are detected at the
    next scTidy step and recorded as an ``untracked_modification`` history step (what changed, plus
    any Scanpy parameters found in ``uns``, checked against the data). ``obj.native(sc.pp.scale,
    max_value=10)`` records the function and all its parameters instead (see
    docs/ANALYSIS_HISTORY.md).

    Core methods:

    - ``filter``, ``arrange``, ``select``, ``select_features``, ``mutate``, ``subset``, ``fetch``,
    ``count``, ``group_by``, ``summarise``, ``slice_head``, ``slice_sample``, ``distinct``,
    ``rename``, ``join``, ``separate``, ``unite``: tidy verbs on cell metadata (see
    ``sctidy.core.verbs``); ``bind_rows``, ``pivot_longer``, ``pivot_wider``: DataFrame reshaping.

    - ``validate(strict=False)``: checks the AnnData and the ``uns['sctidy']`` registry (strict
    mode checks registered sources, reductions and defaults); returns ``{'cells', 'features',
    'registered'}``.

    - ``expression(source=None, obs_ids=None, feature_ids=None, copy=True)``: matrix from a
    registered source (default source if ``None``).

    - ``embedding(name=None)``: a registered reduction or ``obsm`` key (default reduction if
    ``None``).

    - ``results(kind, name=None)``: deep copy of a recorded result in
    ``uns['sctidy']['analyses']``.

    - ``set_idents(column, *, levels=None, ordered=None, inplace=False)``: registers a categorical
    active identity column.

    - ``set_default_source(source, *, inplace=False)``: registers ``'X'``, ``'raw'`` or
    ``'layer:<name>'`` as the default expression source.

    - ``set_default_sample(column, *, inplace=False)``: registers the obs column used when
    ``sample_column=None``.

    - ``get_history()``, ``methods_text()``: recorded analysis history and Methods text (see
    ``sctidy.core.history``).

    - ``pipe(function, *args, **kwargs)``: ``function(obj, ...)`` inside a chain; ``peek(n)`` and
    ``glimpse()`` print the metadata table or the AnnData summary and return the object.

    Analysis methods: each has the name of the function it delegates to, with the object as
    ``data`` (``obj.filter_qc(...)`` is ``filter_qc(obj, ...)``). The Seurat name of the
    corresponding R function is given in parentheses where it differs:

    - Input and QC: ``check_sc_input``, ``annotate_sc_features``, ``calculate_qc``,
    ``calculate_gene_qc``, ``calculate_qc_metrics``, ``add_qc_metrics``, ``preview_qc``,
    ``filter_qc``, ``flag_sc_qc``, ``filter_flagged_cells``, ``summarize_cell_retention``,
    ``call_droplet_cells``, ``run_scrublet``, ``run_scdblfinder``, ``remove_doublets``,
    ``standardize_column_names``, ``add_gene_positions``, ``set_metadata``.

    - Normalisation, features and reductions: ``normalize_log1p`` (NormalizeData),
    ``mark_low_expression``, ``select_highly_variable`` (FindVariableFeatures), ``scale_data``
    (ScaleData), ``run_sctransform`` (SCTransform), ``add_module_score`` (AddModuleScore),
    ``score_cell_cycle`` (CellCycleScoring), ``add_ucell_score`` (AddModuleScore_UCell),
    ``run_pca`` (RunPCA), ``run_diffusion_map`` (RunDiffusionMap), ``run_scanpy_umap`` (RunUMAP),
    ``run_seurat_umap`` (RunUMAP), ``rerun_umap``.

    - Integration and clustering: ``run_harmony`` (RunHarmony), ``run_seurat_integration``
    (IntegrateLayers), ``run_fastmnn`` (fastMNN), ``run_samples_clustering``, ``build_neighbors``
    (FindNeighbors; Scanpy or
    Seurat SNN), ``find_clusters`` (FindClusters; Scanpy or Seurat), ``find_subclusters``
    (FindSubCluster), ``rerun_subclustering``, ``summarize_cluster_transitions``,
    ``plot_clustree_overlay``.

    - Markers and annotation: ``find_all_markers`` (FindAllMarkers), ``annotate_cells_manual``,
    ``annotate_clusters``, ``map_annotations``, ``run_singler`` (SingleR),
    ``summarize_celltype_qc``, ``transfer_cell_labels``, ``predict_cell_labels``,
    ``find_transfer_anchors`` (FindTransferAnchors), ``apply_cell_label_prediction``,
    ``calculate_gene_score_correlation``, ``summarize_celltype_state_expression``,
    ``summarize_state_expression``, ``estimate_reference_similarity``.

    - Sample handling: ``split_by_sample``, ``split_by_ident``, ``rename_cells_to_barcode``,
    ``remove_cell_prefix``.

    - Trajectories: ``preprocess_monocle3_cds``, ``align_monocle3_cds``,
    ``reduce_monocle3_dimension``, ``cluster_monocle3_cells``, ``learn_monocle3_graph``,
    ``order_monocle3_cells`` (Monocle 3), ``downsample_cells``, ``build_trajectory_input``,
    ``prepare_trajectory_input``, ``run_paga``, ``run_dpt``,
    ``select_pseudotime_composition_bins``, ``compare_pseudotime_composition_bin_sensitivity``,
    ``apply_pseudotime_composition_bins``, ``run_slingshot``, ``run_monocle3_trajectory``,
    ``map_umap_to_monocle3``, ``add_monocle2_trajectory_to_anndata``,
    ``add_monocle2_custom_group``.

    - Velocity and fate: ``add_velocity_layers_from_loom``, ``prepare_velocity_input``,
    ``run_velocity``, ``plot_rna_velocity``, ``plot_velocity_result``,
    ``run_cellrank_transition``, ``run_cellrank_fate``, ``plot_cellrank_result``.

    - Cell-cell communication: ``run_nichenet``.

    - CNV, abundance and spatial: ``run_infercnv``, ``score_cnv``, ``score_ithgex``,
    ``score_ithcna``, ``build_milo_nhoods``, ``build_spatial_neighbors``, ``build_banksy_matrix``,
    ``build_niche_assay``.

    Parameters
    ----------
    adata : required
        Native in-memory ``anndata.AnnData``.
    copy : default False
        Bool; ``True`` wraps a copy (including copied obs/var metadata) instead of the given
        object. With ``False`` and an AnnData the caller still holds (``sctidy_object(adata)``),
        its matrices are not shared read-only with later results: the first non-inplace step copies
        them, so an edit made later through that handle cannot reach a result. An AnnData passed
        directly (``sctidy_object(sc.read_h5ad(path))``) and objects returned by scTidy share
        unchanged matrices as usual.
    validate : default 'basic'
        ``'basic'`` (structural validation plus ``validate(strict=False)``), ``'strict'``
        (``validate(strict=True)``) or ``False`` (structural validation only).

    Examples
    --------
    >>> from sctidy.core.tidy_object import sctidy_object
    >>> obj = sctidy_object(adata, validate='strict')
    """
    def __init__(self, adata, *, copy=False, validate='basic'):
        refs = sys.getrefcount(adata)    # first: no extra local references yet
        raw = vars(adata).get('_raw') if isinstance(adata, ad.AnnData) else None
        held = refs - (getattr(raw, '_adata', None) is adata) > _TEMPORARY_REFS   # Raw refers back
        del raw
        wrapped = isinstance(adata, sctidy_object)
        if wrapped: adata = adata._adata   # re-wrapping shares the same AnnData
        if not isinstance(adata, ad.AnnData): raise TypeError('expected native AnnData or sctidy_object')
        if adata.isbacked: raise ValueError('backed AnnData is unsupported; call .to_memory() explicitly')
        if not isinstance(copy, bool): raise TypeError('copy must be bool')
        if validate not in ('basic', 'strict', False): raise ValueError("validate must be 'basic', 'strict', or False")
        _validate(adata)
        self._adata = adata.copy() if copy else adata
        if copy:
            self._adata.obs = _copy_metadata(self._adata.obs); self._adata.var = _copy_metadata(self._adata.var)
        if validate is not False: self.validate(strict=validate == 'strict')
        if not copy and not wrapped and held and _external_caller():
            _native.adopt(self._adata)    # the caller still holds ``adata``: never alias its matrices

    @property
    def adata(self):
        """The wrapped ``AnnData`` (the same object, not a copy).

        Accessed from user code, its matrices are writable and edits stay in this object; a
        matrix still shared with another scTidy object is copied first. The next scTidy step
        records such edits as an ``untracked_modification`` history step (``native()`` records
        the function and its parameters instead). An inplace step that replaces the wrapped
        AnnData (``native(..., inplace=True)`` with a function returning a new AnnData) leaves
        earlier handles on the old one.
        """
        if _external_caller():
            _native.expose(self._adata)
        return self._adata
    @property
    def type(self):
        """Class name, ``'sctidy_object'`` (read only); see also ``shape``."""
        return type(self).__name__
    @property
    def meta(self):
        """Cell metadata ``adata.obs`` (the native DataFrame; edits are recorded like ``obj.obs``)."""
        if _external_caller():
            _native.expose(self._adata, False)
        return self._adata.obs
    @property
    def features(self):
        """Feature metadata ``adata.var`` (the native DataFrame; edits are recorded like ``obj.var``)."""
        if _external_caller():
            _native.expose(self._adata, False)
        return self._adata.var
    @property
    def metadata(self):
        """Alias of ``meta`` (cell metadata, like Seurat ``obj@meta.data``)."""
        if _external_caller():
            _native.expose(self._adata, False)
        return self._adata.obs

    @property
    def colnames(self):
        """Cell IDs as a ``list`` (Seurat ``colnames(obj)``; read only, a new list each time)."""
        return self._adata.obs_names.tolist()

    @property
    def rownames(self):
        """Feature (gene) IDs as a ``list`` (Seurat ``rownames(obj)``; read only, a new list each
        time)."""
        return self._adata.var_names.tolist()

    def __getitem__(self, column):
        """``obj['col']``: detached metadata column Series (like Seurat ``obj$col``)."""
        from sctidy.core._tidy_frame import _column
        return _column(self._adata.obs, column)

    # __getitem__ must not make the wrapper iterable through the legacy protocol.
    __iter__ = None

    # Tidy verbs on cell metadata; implementations live in sctidy.core.verbs
    # (see docs/TIDY_VERBS.md). ``@name`` in expressions resolves in the caller.
    def filter(self, *conditions, drop_levels=False, inplace=False) -> 'sctidy_object':
        """Keep cells satisfying all query strings/callables; NA drops the cell.

        Parameters
        ----------
        *conditions
            Query strings, boolean Series/arrays or callables taking the metadata frame and
            returning one boolean per row.
        drop_levels : default False
            Bool; ``True`` removes categorical levels no kept row uses and trims
            ``uns['<column>_colors']`` to the kept levels.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        filtered ``sctidy_object`` (expression and metadata subset), or a detached ``DataFrame``
        for DataFrame input. Raises if no cell is kept (object input only; DataFrame input may
        return an empty table).

        Examples
        --------
        >>> obj = obj.filter("pct_mt < 5", "nCount_RNA > 500")
        """
        from sctidy.core._tidy_frame import _caller_env
        from sctidy.core.verbs import _filter_object
        return _filter_object(self, conditions, _caller_env(1), inplace, drop_levels)

    def arrange(self, *keys, na_position='last', inplace=False) -> 'sctidy_object':
        """Reorder cells by metadata keys (names, col expressions, desc); NA last or first.

        Parameters
        ----------
        *keys
            Column names, ``col`` expressions or ``desc(key)``; earlier keys take precedence. No
            keys keeps the order.
        na_position : default 'last'
            ``'last'`` or ``'first'``: where missing values go.
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper to the reordered AnnData and
            returns it.

        Returns
        -------
        reordered ``sctidy_object``, or a detached ``DataFrame`` for DataFrame input.

        Examples
        --------
        >>> obj = obj.arrange('sample', 'nCount_RNA')
        """
        from sctidy.core.verbs import _arrange_object
        return _arrange_object(self, keys, inplace, na_position)

    def select(self, *columns, drop=None, inplace=False) -> 'sctidy_object':
        """Keep chosen obs metadata columns (names/selectors); ``drop=`` excludes.

        Parameters
        ----------
        *columns
            Column names, lists of names or selectors to keep; if empty, all columns are kept
            before ``drop``.
        drop : default None
            Name, selector or list of them to exclude.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` with the selected obs columns (expression matrices are shared, metadata
        copied), or a ``DataFrame`` for DataFrame input.

        Examples
        --------
        >>> obj = obj.select('sample', 'celltype', 'pct_mt')
        """
        from sctidy.core.verbs import _select_object
        return _select_object(self, columns, drop, inplace, 'obs')

    def select_features(self, *columns, drop=None, inplace=False) -> 'sctidy_object':
        """Keep chosen var (feature metadata) columns; ``drop=`` excludes.

        Parameters
        ----------
        *columns
            var column names or selectors to keep.
        drop : default None
            Name, selector or list of them to exclude.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` with the selected var columns.

        Examples
        --------
        >>> obj = obj.select_features('highly_variable')
        """
        from sctidy.core.verbs import _select_object
        return _select_object(self, columns, drop, inplace, 'var')

    def mutate(self, /, *, by=None, inplace=False, **columns) -> 'sctidy_object':
        """Add/replace obs columns from expressions, callables, scalars or arrays.

        Parameters
        ----------
        by : default None
            Column name or list (dplyr ``.by``): each value is evaluated within each group; row
            order is kept; grouping columns cannot be overwritten.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.
        **columns
            ``name=value``, where value is an expression string, a ``col`` expression or value
            function (``case_when``, ``recode``, ``coalesce``, ``str_c``, ``n``), a callable taking
            the frame, a scalar, an aligned Series or an array of length n_cells.

        Returns
        -------
        ``sctidy_object`` with updated obs, or a new ``DataFrame`` for DataFrame input.

        Examples
        --------
        >>> obj = obj.mutate(high_mt='pct_mt > 10')
        """
        from sctidy.core._tidy_frame import _caller_env, _mutated
        from sctidy.core.verbs import _bool, _commit_obs
        env = _caller_env(1); inplace = _bool(inplace)
        return _commit_obs(self, _mutated(self._adata.obs, columns, env, by), inplace)

    def subset(self, cells=None, features=None, *, drop_levels=False, invert=False, inplace=False) -> 'sctidy_object':
        """Seurat-style subset: cells/features as condition, IDs, selector or mask.

        Parameters
        ----------
        cells : default None
            Condition string or callable on obs, list of cell IDs, ``Selector`` on cell names, or
            boolean mask; ``None`` keeps all cells.
        features : default None
            Same forms evaluated against var / feature IDs; ``None`` keeps all features.
        drop_levels : default False
            Bool; as in ``filter``.
        invert : default False
            Bool; ``True`` keeps the complement on each specified axis in original order. No
            matches keep the entire axis. Matching the entire axis or omitting both ``cells`` and
            ``features`` raises ``ValueError`` when inverting.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        subset ``sctidy_object``. Raises if nothing is selected.

        Examples
        --------
        >>> obj = obj.subset(cells="celltype == 'T cell'", features=['CD3E', 'CD3D', 'CD8A'])
        """
        from sctidy.core._tidy_frame import _caller_env
        from sctidy.core.verbs import _subset_from_specs
        return _subset_from_specs(self, cells, features, _caller_env(1), drop_levels=drop_levels,
                                  invert=invert, inplace=inplace)

    def fetch(self, variables, *, source=None, layer=None, max_values=1000000):
        """Seurat ``FetchData``: metadata, features and embedding columns by cell.

        Parameters
        ----------
        variables : required
            One name (optionally prefixed) or selector, or a list of them (R ``c(...)``); selectors
            match obs columns and feature names.
        source : default None
            Expression source for features (``'X'``, ``'raw'``, ``'layer:<name>'``); ``None`` uses
            the registered default source.
        layer : default None
            Shortcut for ``source='layer:<layer>'``; cannot be combined with ``source``.
        max_values : default 1000000
            Maximum n_cells x n_features values densified for feature columns; larger requests
            raise.

        Returns
        -------
        ``pandas.DataFrame`` indexed by cell, one column per requested variable in request order.

        Examples
        --------
        >>> df = obj.fetch(['celltype', 'CD3E', 'MS4A1'], layer='lognorm')
        """
        from sctidy.core._tidy_frame import _spec_list
        from sctidy.core.verbs import _fetch_object
        return _fetch_object(self, _spec_list(variables, 'fetch() variables'), source, layer,
                             max_values)

    def count(self, *columns, prop=False, sort=False, name='n', drop_unused=True):
        """Cells per metadata combination; ``prop`` is within all-but-last groups.

        Parameters
        ----------
        *columns
            Grouping column names or selectors; none gives the total count.
        prop : default False
            Bool; add a ``prop`` column, the proportion within all-but-the-last grouping column
            (within the total for one column).
        sort : default False
            Bool; sort by count, descending.
        name : default 'n'
            Name of the count column.
        drop_unused : default True
            Bool; ``False`` includes empty combinations like dplyr ``.drop = FALSE``.

        Returns
        -------
        ``pandas.DataFrame`` with the grouping columns, the count column and optionally ``prop``.

        Examples
        --------
        >>> counts = obj.count('sample', 'celltype', prop=True)
        """
        from sctidy.core._tidy_frame import _count
        return _count(self._adata.obs, columns, prop, sort, name, drop_unused)

    def group_by(self, *columns, drop_unused=True):
        """Grouped metadata view with ``summarise``/``count``.

        Parameters
        ----------
        *columns
            Grouping column names or selectors (at least one).
        drop_unused : default True
            Bool; as in ``count``.

        Returns
        -------
        ``GroupedFrame``.

        Examples
        --------
        >>> grouped = obj.group_by('sample')
        """
        from sctidy.core.verbs import GroupedFrame
        return GroupedFrame(self._adata.obs, columns, drop_unused)

    def summarise(self, /, *, by=None, **aggregations):
        """Metadata summary: one row, or one per group of the ``by`` columns.

        Parameters
        ----------
        by : default None
            Column name or list; same as ``group_by(...).summarise(...)`` with observed groups. Not
            allowed with a ``GroupedFrame``.
        **aggregations
            ``name=spec``, where spec is a ``(column, function name or callable)`` tuple, a
            callable taking the (group) frame, an expression string, or a ``col`` expression /
            value function such as ``n()``; each must reduce to one value. At least one is
            required.

        Returns
        -------
        ``pandas.DataFrame`` with the grouping columns (if any) and one column per aggregation.

        Examples
        --------
        >>> summary = obj.summarise(by='celltype', mean_pct_mt=('pct_mt', 'mean'))
        """
        from sctidy.core._tidy_frame import _caller_env, _group_columns, _summarise
        frame = self._adata.obs
        columns = [] if by is None else _group_columns(frame, [by])
        return _summarise(frame, columns, True, aggregations, _caller_env(1))

    def slice_head(self, n=None, *, prop=None, by=None, order_by=None, inplace=False) -> 'sctidy_object':
        """First ``n``/``prop`` cells per group after ``order_by``; cell order is kept.

        Parameters
        ----------
        n : default None
            Nonnegative int rows per group; ``None`` gives 1 when ``prop`` is also ``None``.
        prop : default None
            Fraction in [0, 1] per group, rounded down; not with ``n``.
        by : default None
            Grouping column name or list; not with a ``GroupedFrame``.
        order_by : default None
            ``arrange`` key or list of keys (e.g. ``desc('score')``); missing values last.
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

        Returns
        -------
        ``sctidy_object`` (raises if no cell is kept) or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.slice_head(n=100, by='celltype', order_by='nCount_RNA')
        """
        from sctidy.core.verbs import _slice_head_object
        return _slice_head_object(self, n, prop, by, order_by, inplace)

    def slice_sample(self, n=None, *, prop=None, by=None, replace=False, random_seed=0,
                     inplace=False) -> 'sctidy_object':
        """Random ``n``/``prop`` cells per group; cell order is kept.

        Parameters
        ----------
        n : default None
            Nonnegative int per group (1 when ``n`` and ``prop`` are ``None``); without ``replace``
            at most the group size.
        prop : default None
            Fraction per group, rounded down; above 1 only with ``replace``.
        by : default None
            Grouping column name or list.
        replace : default False
            Bool; sample with replacement (DataFrames only; objects raise).
        random_seed : default 0
            Nonnegative int seed.
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

        Returns
        -------
        ``sctidy_object`` (cell order kept) or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.slice_sample(n=500, by='sample', random_seed=1)
        """
        from sctidy.core.verbs import _slice_sample_object
        return _slice_sample_object(self, n, prop, by, replace, random_seed, inplace)

    def distinct(self, *columns, keep='first', inplace=False) -> 'sctidy_object':
        """Cells whose metadata ``columns`` values are not repeated.

        Parameters
        ----------
        *columns
            Column names or selectors; none uses all columns.
        keep : default 'first'
            ``'first'``, ``'last'`` or ``False`` (drop every repeated row).
        inplace : default False
            Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.distinct('sample', 'celltype')
        """
        from sctidy.core.verbs import _distinct_object
        return _distinct_object(self, columns, keep, inplace)

    def rename(self, mapping, *, inplace=False) -> 'sctidy_object':
        """Rename obs columns ({'old': 'new'}); idents record and palettes follow.

        Parameters
        ----------
        mapping : required
            ``dict`` ``{'old': 'new'}`` of non-empty names.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.rename({'celltype': 'cell_type'})
        """
        from sctidy.core.verbs import _rename_object
        return _rename_object(self, mapping, inplace)

    def separate(self, column, into, *, sep='_', too_few='error', too_many='error', remove=True,
                 inplace=False) -> 'sctidy_object':
        """Split the text obs ``column`` at ``sep`` into the obs columns ``into``.

        Parameters
        ----------
        column : required
            Text (string or categorical) column to split.
        into : required
            List of new column names; ``None`` skips a piece.
        sep : default '_'
            Nonempty separator, matched literally.
        too_few : default 'error'
            ``'error'`` or ``'align_start'`` (missing pieces are NA).
        too_many : default 'error'
            ``'error'``, ``'drop'`` (extra pieces dropped) or ``'merge'`` (rest kept in the last
            column).
        remove : default True
            Bool; drop ``column``.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.separate('sample', ['donor', 'timepoint'], sep='_')
        """
        from sctidy.core.verbs import _separate_object
        return _separate_object(self, column, into, sep, too_few, too_many, remove, inplace)

    def unite(self, column, *columns, sep='_', remove=True, skip_na=False, inplace=False) -> 'sctidy_object':
        """Join obs ``columns`` into the text obs column ``column`` with ``sep``.

        Parameters
        ----------
        column : required
            Name of the new column; may reuse a joined column's name when ``remove=True``.
        *columns
            Column names or selectors to join (at least one).
        sep : default '_'
            Separator string.
        remove : default True
            Bool; drop the joined columns.
        skip_na : default False
            Bool; join the values present instead of giving NA (NA when all are missing).
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.unite('sample_celltype', 'sample', 'celltype', remove=False)
        """
        from sctidy.core.verbs import _unite_object
        return _unite_object(self, column, columns, sep, remove, skip_na, inplace)

    def set_group_order(self, column, order, *, drop_unlisted=False, inplace=False) -> 'sctidy_object':
        """Set the category order of one cell metadata column (r_scripts ``set_seurat_group_order``).

        Parameters
        ----------
        column : required
            Name of an existing metadata column.
        order : required
            Non-empty sequence of unique level names in the desired order.
        drop_unlisted : default False
            Bool; values present in the data but not in ``order`` raise ``ValueError`` (``False``),
            or warn and become NA (``True``). Listed levels absent from the data warn and are not
            kept as empty categories.
        inplace : default False
            Bool; ``True`` modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` with the reordered column.

        Examples
        --------
        >>> obj = obj.set_group_order('celltype', ['B cell', 'T cell', 'Macrophage'])
        """
        from sctidy.core.verbs import set_group_order
        return set_group_order(self, column, order, drop_unlisted=drop_unlisted, inplace=inplace)

    def join(self, y, /, by, *, how='left', relationship='many-to-one', suffix=None,
             inplace=False) -> 'sctidy_object':
        """Left join table ``y`` onto the cell metadata by key columns.

        Parameters
        ----------
        y : required
            ``pandas.DataFrame``.
        by : required
            Key name, list of names or ``dict`` ``{x_column: y_column}``.
        how : default 'left'
            ``'left'``, ``'inner'``, ``'full'``, ``'semi'`` or ``'anti'``; objects: ``'left'``
            only.
        relationship : default 'many-to-one'
            Checked key multiplicity: ``'many-to-one'``, ``'one-to-one'``, ``'one-to-many'`` or
            ``'many-to-many'``; objects: the first two only.
        suffix : default None
            ``(x_suffix, y_suffix)`` for shared non-key columns.
        inplace : default False
            Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

        Returns
        -------
        ``sctidy_object`` with added obs columns (cells unchanged) or ``DataFrame``.

        Examples
        --------
        >>> obj = obj.join(sample_info, by='sample')
        """
        from sctidy.core.verbs import join
        return join(self, y, by, how=how, relationship=relationship, suffix=suffix,
                    inplace=inplace)


    @property
    def idents(self):
        record = _record(self._adata); defaults = _mapping(record, 'defaults')
        col = defaults.get('idents')
        if not isinstance(col, str) or col not in self.meta: raise ValueError(f'active identities column {col!r} is absent')
        s = self.meta[col]
        return s.copy(deep=True) if isinstance(s.dtype, pd.CategoricalDtype) else pd.Series(pd.Categorical(s), index=s.index, name=s.name)

    def copy(self) -> 'sctidy_object':
        """Independent deep copy (AnnData and metadata copied), as ``sctidy_object(obj, copy=True)``.

        Returns
        -------
        ``sctidy_object`` wrapping a copy of the AnnData.

        Examples
        --------
        >>> backup = obj.copy()
        """
        return sctidy_object(self._adata, copy=True, validate=False)

    def native(self, function, /, *args, inplace=False, **kwargs) -> 'sctidy_object':
        """Runs an AnnData function (e.g. Scanpy) on this object and records it in the history.

        ``function(adata, *args, **kwargs)`` runs on a copy of the wrapped AnnData (or on the
        AnnData itself with ``inplace=True``); a function that modifies its input in place and
        returns None (``sc.pp.scale``) and one that returns an AnnData (``copy=True``) both work.
        The history step stores the function's public name (``scanpy.pp.scale``), the explicit
        parameters, all other default parameter values and the package versions, and
        ``methods_text()`` describes it with every parameter. Prefer scTidy functions where they
        exist; they are rejected here because they record themselves.

        Parameters
        ----------
        function : required
            Callable whose first argument is an ``AnnData``; not a scTidy function.
        *args
            Further positional arguments for ``function``.
        inplace : default False
            Bool; ``True`` runs on the wrapped AnnData and returns this object; ``False`` runs on a
            copy (the matrices are duplicated for the call) and returns a new object. With
            ``True``, a function that returns a new AnnData (``copy=True``, a subset) replaces the
            wrapped AnnData: a handle taken earlier with ``obj.adata`` then refers to the old data,
            so take ``obj.adata`` again. A returned view is copied into an actual AnnData.
        **kwargs
            Keyword arguments for ``function``.

        Returns
        -------
        ``sctidy_object`` (this object when ``inplace=True``).

        Examples
        --------
        >>> import scanpy as sc
        >>> obj = obj.native(sc.pp.scale, max_value=10)
        >>> obj = obj.native(sc.tl.umap, min_dist=0.3)
        """
        return _native.run_native(self, function, args, kwargs, inplace)

    def write_h5ad(self, filename, **kwargs):
        """Writes the wrapped AnnData to an ``.h5ad`` file (``AnnData.write_h5ad``); explicit save only.

        Parameters
        ----------
        filename : required
            Output path.
        **kwargs
            Passed to ``AnnData.write_h5ad`` (e.g. ``compression='gzip'``).

        Returns
        -------
        ``None``.

        Examples
        --------
        >>> obj.write_h5ad('cleaned.h5ad')
        """
        from sctidy.core._h5ad_io import plan_h5ad, warn_conversions, write_atomic
        adata = self._adata
        with _native.saved(adata):           # the file records native edits; the object is restored
            plan = plan_h5ad(adata)          # TypeError before anything is written
            if adata.is_view and plan.swaps:     # never turn the wrapped view into a copy
                adata = adata.copy()
                plan = plan_h5ad(adata)
            warn_conversions(plan)
            write_atomic(adata, filename, plan, **kwargs)

    def update_h5ad(self, filename, *, check_matrices=True):
        """Rewrites ``obs``, ``var``, ``uns`` and ``obsm`` of an existing ``.h5ad`` file, after checking
        that everything else in it equals this object; explicit save only.

        Differences in ``obs``, ``var``, ``uns`` and ``obsm`` (keys added, removed or changed) are
        detected automatically, so no ``obsm`` keys need to be named. Matrices such as ``X``, layers,
        ``varm``, ``obsp``, ``varp`` and ``raw`` must equal the file; a difference raises ``ValueError``
        before anything is written. When only ``obs``, ``var`` and ``uns`` changed, the other elements
        are copied with HDF5 object copy into a new file that replaces the old one; when ``obsm`` also
        changed, the new metadata and changed ``obsm`` keys are written in place under temporary names
        and swapped in with a backup group, rolling back and falling back to the atomic whole-file
        rewrite on failure.

        Parameters
        ----------
        filename : required
            Existing ``.h5ad`` file holding this object's data.
        check_matrices : default True
            Bool; ``True`` compares checksums of ``X``, layers, ``varm``, ``obsp``, ``varp``,
            ``raw`` and of existing ``obsm`` keys with the file; ``False`` compares only keys and
            shapes (faster; a same-shape change of values goes unnoticed and is not written).

        Returns
        -------
        ``None``.

        Examples
        --------
        >>> obj = st.read_sc_object('annotated.h5ad')
        >>> obj = obj.annotate_cells_manual(groupby='celltype', mapping={'PT': 'Epithelial'}, column='maintype')
        >>> obj.update_h5ad('annotated.h5ad')
        """
        from sctidy.core._h5ad_io import update_metadata
        update_metadata(self._adata, filename, check_matrices=check_matrices)

    def validate(self, strict=False):
        """Checks the AnnData and the ``uns['sctidy']`` registry.

        Parameters
        ----------
        strict : default False
            Bool; ``True`` also checks that the schema version is ``'1.0'`` and that every
            registered source, reduction and default exists with valid dimensions.

        Returns
        -------
        dict ``{'cells', 'features', 'registered'}``.

        Examples
        --------
        >>> report = obj.validate(strict=True)
        """
        if not isinstance(strict, bool): raise TypeError('strict must be bool')
        _validate(self._adata); r = _record(self._adata)
        sources, reds, defaults = (_mapping(r, k) for k in ('sources','reductions','defaults'))
        if 'schema_version' in r and r['schema_version'] != '1.0': raise ValueError("schema_version must be '1.0'")
        if strict:
            if r.get('schema_version') != '1.0': raise ValueError("strict validation requires schema_version '1.0'")
            for name, entry in sources.items():
                if name == 'X': matrix = self._adata.X
                elif name == 'raw' and self._adata.raw is not None: matrix = self._adata.raw.X
                elif isinstance(name,str) and name.startswith('layer:') and name[6:] in self._adata.layers: matrix=self._adata.layers[name[6:]]
                else: raise ValueError(f'registered source {name!r} has no physical matrix')
                if matrix is None or matrix.shape[0] != self._adata.n_obs: raise ValueError(f'registered source {name!r} has invalid dimensions')
                if not isinstance(entry,dict): raise ValueError(f'source {name!r} registration must be a mapping')
            for name,entry in reds.items():
                if isinstance(entry, str): key=entry; dims=None; source=None
                elif isinstance(entry, dict): key=entry.get('key'); dims=entry.get('n_dims'); source=entry.get('source')
                else: raise ValueError(f'registered reduction {name!r} must be a string or mapping')
                if not isinstance(key,str) or key not in self._adata.obsm: raise ValueError(f'registered reduction {name!r} key {key!r} is absent')
                x=self._adata.obsm[key]
                if getattr(x,'ndim',0)!=2 or x.shape[0]!=self._adata.n_obs or (dims is not None and x.shape[1]!=dims): raise ValueError(f'reduction {name!r} has invalid dimensions')
                if source not in (None, 'unknown') and source not in sources: raise ValueError(f'reduction {name!r} source is not registered')
            src=defaults.get('source'); red=defaults.get('reduction')
            if src is not None and src not in sources: raise ValueError('default source is not registered')
            # The default reduction is a registered name or a name that resolves to one obsm key
            # (written by run_pca and the integration functions; see core._artifacts).
            if red is not None and red not in reds:
                from sctidy.core._artifacts import default_reduction
                if default_reduction(self._adata) != red: raise ValueError('default reduction is not registered')
            ident=defaults.get('idents')
            if ident is not None:
                if not isinstance(ident,str) or ident not in self.meta: raise ValueError(f'active identities column {ident!r} is absent')
                if not isinstance(self.meta[ident].dtype,pd.CategoricalDtype): raise ValueError('active identities must be categorical')
        # Analysis history alone is not a registration.
        return {'cells':self._adata.n_obs,'features':self._adata.n_vars,'registered':any(k not in ('history', _native.BASELINE) for k in r)}

    def _embedding_key(self,name=None):
        r=_record(self._adata); reds=_mapping(r,'reductions')
        if name is None: name=_mapping(r,'defaults').get('reduction')
        if name is None: raise ValueError('no default reduction registered; provide name')
        if not isinstance(name,str): raise TypeError('embedding name must be a string')
        entry=name if name.startswith('X_') and name in self._adata.obsm else reds.get(name,name)
        key=entry.get('key') if isinstance(entry,dict) else entry
        if not isinstance(key,str): raise ValueError(f'invalid embedding key for {name!r}')
        physical=key if key in self._adata.obsm else (f'X_{key}' if not key.startswith('X_') and f'X_{key}' in self._adata.obsm else None)
        if physical is None: raise ValueError(f'embedding {name!r} (key {key!r}) is absent')
        return physical

    @single_threaded
    def set_embedding(self, embedding, *, key='X_umap', columns=None, overwrite=False, inplace=False):
        """Import external embedding coordinates; see ``sctidy.core.single_cell.set_embedding``.

        DataFrame and CSV column names must be unique and match exactly (default
        ``cell_id,UMAP_1,UMAP_2``). CSV records must match the header width and
        IDs are read as text, preserving leading zeros. Masked coordinates are
        rejected. Use ``cell_id`` or ``obs_id`` (both must agree by value), else
        the unique index. IDs must be nonblank strings covering ``obs_names``
        exactly, without coercion or trimming. With a RangeIndex, supply an ID
        column, specify ``columns`` or pass a positional ndarray. Without the UMAP
        pair, use exactly two non-ID columns. Explicit ``columns`` overrides
        automatic selection. A registered ``umap`` pointing elsewhere blocks only
        ``X_umap``.

        Parameters
        ----------
        embedding : required
            DataFrame, CSV path, or positional ``(n_obs, 2)`` ndarray.
        key : default 'X_umap'
            Destination ``obsm`` key starting with ``X_``.
        columns : default None
            For DataFrame and CSV inputs only: ``(id_col, x_col, y_col)`` overrides automatic
            selection. A non-``None`` value raises ``ValueError`` for ndarray inputs.
        overwrite : default False
            Replace the existing key; warn on registered or downstream references.
        inplace : default False
            Modify this object in place.

        Returns
        -------
        ``sctidy_object`` copy, or this object when ``inplace=True``.

        Examples
        --------
        >>> obj = obj.set_embedding(embedding_table)
        """
        from sctidy.core.single_cell import set_embedding
        return set_embedding(self, embedding, key=key, columns=columns, overwrite=overwrite, inplace=inplace)

    def get_embedding(self,name=None):
        """Embedding coordinates with an ``obs_id`` column (see ``get_embedding``).

        Method form of ``sctidy.core.single_cell.get_embedding`` applied to this object.

        Parameters
        ----------
        name : default None
            Registered reduction name (e.g. ``'umap'``) or an ``obsm`` key (``'X_umap'``); ``None``
            uses the registered default reduction.

        Returns
        -------
        DataFrame with ``obs_id`` followed by the embedding columns.

        Examples
        --------
        >>> table = obj.get_embedding('umap')
        """
        from sctidy.core.single_cell import get_embedding
        return get_embedding(self._adata,self._embedding_key(name))


    @single_threaded
    def preprocess_monocle3_cds(self, *, source=None, method='PCA', n_dims=50, normalization_method='log',
                      use_genes=None, scaling=True, random_seed=2016, output_key=None,
                      size_factor_column='monocle3_size_factor',
                      result_key='monocle3_preprocessing', inplace=False) -> 'sctidy_object':
        """Monocle3 preprocess_cds; see preprocess_monocle3_cds.

        Parameters
        ----------
        source : default None
            Raw integer counts: ``'X'`` or ``'layer:<key>'`` naming an existing layer (``raw``
            unsupported: its own feature axis). ``None`` picks the source registered as raw counts
            in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none.
        method : default 'PCA'
            Reduction method: ``'PCA'`` or ``'LSI'``.
        n_dims : default 50
            Number of components; must be smaller than both the number of cells and the number of
            retained genes (no silent truncation).
        normalization_method : default 'log'
            ``'log'`` (log2(count/SF+1)), ``'size_only'`` (count/SF) or ``'none'``.
        use_genes : default None
            Optional feature IDs to restrict the reduction to; all must exist in ``var_names``.
            Genes with zero total after normalization are always dropped.
        scaling : default True
            PCA only: scale genes to unit sample SD before the SVD (PCA always centers). Ignored
            for LSI.
        random_seed : default 2016
            Seed passed to the sparse SVD solver.
        output_key : default None
            ``obsm`` key for the coordinates; ``None`` uses ``'X_monocle3_pca'`` or
            ``'X_monocle3_lsi'``.
        size_factor_column : default 'monocle3_size_factor'
            ``obs`` column that receives the size factors.
        result_key : default 'monocle3_preprocessing'
            ``uns`` key for the fitted model (loadings, singular values, center/scale, explained
            variance, retained feature IDs, parameters).
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy. Views
            cannot be modified in place.

        Returns
        -------
        AnnData (or ``sctidy_object`` when given one) with ``obs[size_factor_column]``,
        ``obsm[output_key]`` and ``uns[result_key]`` added.

        Examples
        --------
        >>> obj = obj.preprocess_monocle3_cds(source='layer:counts', method='PCA', n_dims=50)
        """
        from sctidy.trajectory.monocle3_preprocessing import preprocess_monocle3_cds
        return preprocess_monocle3_cds(self, source=source, method=method,
            n_dims=n_dims, normalization_method=normalization_method, use_genes=use_genes, scaling=scaling,
            random_seed=random_seed, output_key=output_key,
            size_factor_column=size_factor_column, result_key=result_key, inplace=inplace)

    @single_threaded
    def align_monocle3_cds(self, *, reduction, alignment_group=None, alignment_k=20,
                 residual_model_formula_str=None, batch_order=None,
                 output_key='X_monocle3_aligned', result_key='monocle3_alignment', inplace=False) -> 'sctidy_object':
        """Monocle3 align_cds; see align_monocle3_cds.

        Parameters
        ----------
        reduction : required
            Lowercase reduction name of the embedding to align (e.g. ``'monocle3_pca'``).
        alignment_group : default None
            ``obs`` column with batch labels for MNN; missing labels are rejected. ``None`` skips
            MNN.
        alignment_k : default 20
            Number of nearest neighbors used to find mutual pairs.
        residual_model_formula_str : default None
            One-sided Patsy formula (e.g. ``'~ Q("bg.300.loading") + qc'``) of ``obs`` covariates
            to regress out; must include an intercept and have full column rank. ``None`` skips
            regression.
        batch_order : default None
            Explicit batch merge order; requires ``alignment_group``. ``None`` uses categorical
            level order, otherwise sorted labels.
        output_key : default 'X_monocle3_aligned'
            ``obsm`` key for the aligned coordinates.
        result_key : default 'monocle3_alignment'
            ``uns`` key for residual-fit and MNN merge diagnostics.
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsm[output_key]`` and ``uns[result_key]`` (keys
        ``embedding_key``, ``output_key``, ``alignment_group``, ``residual``, ``mnn``, ``backend``,
        ``schema_version``).

        Examples
        --------
        >>> obj = obj.align_monocle3_cds(reduction='monocle3_pca', alignment_group='sample')
        """
        from sctidy.trajectory.monocle3_alignment import align_monocle3_cds
        return align_monocle3_cds(self, reduction=reduction,
            alignment_group=alignment_group, alignment_k=alignment_k,
            residual_model_formula_str=residual_model_formula_str, batch_order=batch_order,
            output_key=output_key, result_key=result_key, inplace=inplace)

    @single_threaded
    def reduce_monocle3_dimension(self, *, reduction, output_key='X_monocle3_umap',
                        result_key='monocle3_umap', n_neighbors=15, min_dist=0.1,
                        metric='cosine', n_dims=2, random_seed=2016, inplace=False) -> 'sctidy_object':
        """Monocle3 reduce_dimension (UMAP); see reduce_monocle3_dimension.

        Parameters
        ----------
        reduction : required
            Lowercase reduction name of the input embedding (e.g. ``'monocle3_pca'`` for
            ``obsm['X_monocle3_pca']``); storage keys such as ``'X_pca'`` are rejected.
        output_key : default 'X_monocle3_umap'
            ``obsm`` key for the UMAP coordinates.
        result_key : default 'monocle3_umap'
            ``uns`` key recording the embedding key, seed and UMAP parameters.
        n_neighbors : default 15
            UMAP neighbor count; integer >= 2 and smaller than the number of cells.
        min_dist : default 0.1
            UMAP ``min_dist``, in [0, 1].
        metric : default 'cosine'
            Distance metric passed to umap-learn.
        n_dims : default 2
            Number of output dimensions.
        random_seed : default 2016
            UMAP ``random_state`` and ``transform_seed``.
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsm[output_key]`` and ``uns[result_key]`` added.

        Examples
        --------
        >>> obj = obj.reduce_monocle3_dimension(reduction='monocle3_aligned')
        """
        from sctidy.trajectory.monocle3_preprocessing import reduce_monocle3_dimension
        return reduce_monocle3_dimension(self, reduction=reduction,
            output_key=output_key, result_key=result_key, n_neighbors=n_neighbors,
            min_dist=min_dist, metric=metric, n_dims=n_dims, random_seed=random_seed,
            inplace=inplace)

    @single_threaded
    def cluster_monocle3_cells(self, *, reduction, k=20, cluster_method='leiden', n_iter=2,
                     resolution=None, partition_adjusted_p_value_cutoff=0.05, weight=False, metric='euclidean',
                     random_seed=42, cluster_column='monocle3_clusters',
                     partition_column='monocle3_partitions', result_key='monocle3_clustering',
                     max_memory_bytes=1073741824, inplace=False) -> 'sctidy_object':
        """Monocle3 cluster_cells; see cluster_monocle3_cells.

        Parameters
        ----------
        reduction : required
            Lowercase reduction name of the embedding to cluster (e.g. ``'monocle3_umap'``).
        k : default 20
            Number of nearest neighbors; must be smaller than the number of cells.
        cluster_method : default 'leiden'
            ``'leiden'`` (unweighted CPM, unit node sizes) or ``'louvain'``.
        n_iter : default 2
            Leiden: number of iterations (``n_iterations``); Louvain: number of trials, keeping the
            highest-modularity result (integer >= 1).
        resolution : default None
            Leiden CPM resolution (positive); ``None`` uses 0.0001. Must be ``None`` for Louvain.
        partition_adjusted_p_value_cutoff : default 0.05
            Holm-adjusted p-value threshold for partition links; in [0, 0.5).
        weight : default False
            Louvain only: use Jaccard edge weights. Leiden is always unweighted.
        metric : default 'euclidean'
            Neighbor metric: ``'euclidean'`` or ``'cosine'`` (cosine requires nonzero vectors).
        random_seed : default 42
            Seed for the community-detection worker.
        cluster_column : default 'monocle3_clusters'
            ``obs`` column for cluster labels (categorical, 1-based strings).
        partition_column : default 'monocle3_partitions'
            ``obs`` column for partition labels.
        result_key : default 'monocle3_clustering'
            ``uns`` key for neighbors, edges, weights, membership, partition statistics,
            diagnostics and parameters.
        max_memory_bytes : default 1073741824
            Upper bound on estimated graph storage; exceeding it raises ``MemoryError``.
        inplace : default False
            If ``True``, write into ``data`` and return it; otherwise write into a copy.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obs[cluster_column]``, ``obs[partition_column]`` and
        ``uns[result_key]`` added.

        Examples
        --------
        >>> obj = obj.cluster_monocle3_cells(reduction='monocle3_umap', k=20)
        """
        from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells
        return cluster_monocle3_cells(self, reduction=reduction, k=k,
            cluster_method=cluster_method, n_iter=n_iter, resolution=resolution,
            partition_adjusted_p_value_cutoff=partition_adjusted_p_value_cutoff, weight=weight, metric=metric,
            random_seed=random_seed, cluster_column=cluster_column,
            partition_column=partition_column, result_key=result_key,
            max_memory_bytes=max_memory_bytes, inplace=inplace)

    @single_threaded
    def learn_monocle3_graph(self, *, reduction, partitions=None, clusters=None, n_centers=None,
                           random_seed=2016, max_iter=10, tol=1e-05, gamma=0.5,
                           sigma=0.01, close_loop=True, prune_graph=True, minimal_branch_len=10,
                           euclidean_distance_ratio=1.0, geodesic_distance_ratio=1 / 3,
                           adjusted_p_value_cutoff=0.05, nn_k=25, orthogonal_proj_tip=False,
                           inplace=False, overwrite=False) -> 'sctidy_object':
        """Learn SimplePPT on an explicitly selected reduction; see learn_monocle3_graph.

        Parameters
        ----------
        reduction : required
            Required for object input: lowercase reduction name (e.g. ``'umap'``,
            ``'monocle3_umap'``; storage ``obsm['X_<reduction>']``). Must be ``None`` for DataFrame
            input.
        partitions : default None
            Partition label per cell (Series aligned to the cells or a sequence), or an ``obs``
            column name for object input; ``None`` means a single partition. Missing labels are
            rejected.
        clusters : default None
            Cluster label per cell, same forms as ``partitions``; used to set the default number of
            centers. ``None`` means one cluster.
        n_centers : default None
            Positive integer number of principal nodes per partition (capped at ``n - 1``, as R).
            ``None`` uses ``round(n_clusters_in_partition * 15 * log10(n))``, bounded to [1, n -
            1].
        random_seed : default 2016
            Nonnegative integer seed for k-means initialization.
        max_iter : default 10
            Maximum SimplePPT iterations per partition (R ``learn_graph_control$maxiter`` default
            10).
        tol : default 1e-05
            SimplePPT convergence tolerance.
        gamma : default 0.5
            SimplePPT regularization weight.
        sigma : default 0.01
            SimplePPT bandwidth.
        close_loop : default True
            Bool; add loop edges between tips that pass both the Holm-adjusted link test and the
            geometric criteria. Only principal nodes with cells enter the link test; membership is
            the final principal node and neighbors are exact (documented deviations from R).
        prune_graph : default True
            Bool; prune the principal graph as R ``prune_tree``: side branches whose diameter + 1
            is below ``minimal_branch_len`` and loop-closure edges spanning fewer than
            ``minimal_branch_len`` tree steps are removed.
        minimal_branch_len : default 10
            Positive integer minimal branch length kept when pruning.
        euclidean_distance_ratio : default 1.0
            Positive geometric threshold (Euclidean) for loop closure.
        geodesic_distance_ratio : default 1 / 3
            Positive geometric threshold (geodesic) for loop closure.
        adjusted_p_value_cutoff : default 0.05
            Threshold on the Holm-adjusted cluster-link p-values used for loop closure (R
            ``connect_tips``/``compute_partitions``, where it is fixed at 0.05); in (0, 1].
        nn_k : default 25
            Positive integer neighbor count used for node density and loop closure. As R, node
            density averages the distances to the ``min(nn_k, n - 1) - 1`` nearest other cells of
            the partition.
        orthogonal_proj_tip : default False
            Bool; passed to the cell projection for cells at graph tips.
        inplace : default False
            Object input only: if ``True``, edit and return the input; otherwise work on a copy.
        overwrite : default False
            Object input only: if ``True``, replace an existing ``uns['monocle3_graph']``;
            otherwise an existing key raises an error.

        Returns
        -------
        for DataFrame input, a dict with ``embedding``, ``partitions``, ``clusters``,
        ``partition_codes``, ``node_partition_codes``, ``nodes``, ``edges``, ``projection``,
        ``closest_node``, ``augmented_edges``, ``diagnostics``, ``parameters``, ``schema_version``;
        for object input, AnnData/``sctidy_object`` with that dict in ``uns['monocle3_graph']``.

        Examples
        --------
        >>> obj = obj.learn_monocle3_graph(reduction='monocle3_umap', partitions='monocle3_partitions', clusters='monocle3_clusters')
        """
        from sctidy.trajectory.monocle3_trajectory import learn_monocle3_graph
        return learn_monocle3_graph(self, reduction=reduction, partitions=partitions,
            clusters=clusters, n_centers=n_centers, random_seed=random_seed,
            max_iter=max_iter, tol=tol, gamma=gamma, sigma=sigma,
            close_loop=close_loop, prune_graph=prune_graph,
            minimal_branch_len=minimal_branch_len,
            euclidean_distance_ratio=euclidean_distance_ratio,
            geodesic_distance_ratio=geodesic_distance_ratio,
            adjusted_p_value_cutoff=adjusted_p_value_cutoff, nn_k=nn_k,
            orthogonal_proj_tip=orthogonal_proj_tip, inplace=inplace, overwrite=overwrite)

    @single_threaded
    def order_monocle3_cells(self, *, root_cells=None, root_pr_nodes=None, inplace=False, overwrite=False) -> 'sctidy_object':
        """Order cells on uns['monocle3_graph']; see order_monocle3_cells.

        Parameters
        ----------
        root_cells : default None
            Nonempty unique sequence of cell IDs used as roots. Exactly one of ``root_cells`` and
            ``root_pr_nodes`` is required.
        root_pr_nodes : default None
            Nonempty unique sequence of principal-node names (e.g. ``'Y_1'``) used as roots.
        inplace : default False
            Object input only: if ``True``, edit and return the input; otherwise work on a copy.
        overwrite : default False
            Object input only. A complete matching pseudotime and ordering pair is replaced
            automatically; set ``True`` to replace incomplete or conflicting outputs. Reordering
            updates trajectory root parameters and preserves the graph and tests.

        Returns
        -------
        for dict input, a dict with ``pseudotime`` (DataFrame with column ``Pseudotime``),
        ``root_pr_nodes``, ``root_nearest_cells``; for object input, AnnData/``sctidy_object`` with
        ``obs['monocle3_pseudotime']`` and that dict in ``uns['monocle3_ordering']``. Initial
        ordering records the column as the default pseudotime. Reordering a valid pair preserves
        the existing default, including its absence.

        Examples
        --------
        >>> obj = obj.order_monocle3_cells(root_pr_nodes=['Y_1'])
        """
        from sctidy.trajectory.monocle3_trajectory import order_monocle3_cells
        return order_monocle3_cells(self, root_cells=root_cells, root_pr_nodes=root_pr_nodes,
                                    inplace=inplace, overwrite=overwrite)

    def results(self,kind,name=None):
        """Deep copy of a recorded result in ``uns['sctidy']['analyses']``.

        Parameters
        ----------
        kind : required
            Analysis kind recorded under ``uns['sctidy']['analyses']``.
        name : default None
            Result name within that kind; ``None`` returns the whole kind.

        Returns
        -------
        deep copy of the recorded result.

        Examples
        --------
        >>> velocity_record = obj.results('velocity')
        """
        analyses=_mapping(_record(self._adata),'analyses')
        if kind not in analyses: raise ValueError(f'no recorded results for {kind!r}')
        value=analyses[kind]
        if name is not None:
            if not isinstance(value,dict) or name not in value: raise ValueError(f'no result {name!r}')
            value=value[name]
        return deepcopy(value)

    @single_threaded
    def set_idents(self,column,*,levels=None,ordered=None,inplace=False) -> 'sctidy_object':
        """Make an obs column the active identity, used by grouping parameters left ``None``.

        Method form of ``sctidy.workflows.samples_workflow.set_idents`` applied to this object.

        Parameters
        ----------
        column : required
            Existing categorical (or string) obs column to register as the active identity.
        levels : default None
            Sequence of unique, nonempty string categories giving the level order; ``None`` keeps
            existing categorical levels.
        ordered : default None
            Bool or ``None``; whether the categorical is ordered (``None`` keeps the current
            setting).
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the identity registered (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_idents('celltype')
        """
        from sctidy.workflows.samples_workflow import set_idents
        return set_idents(self, column, levels=levels, ordered=ordered, inplace=inplace)

    def get_idents(self):
        """Active identity column recorded with ``set_idents`` (or by clustering), else None.

        Returns
        -------
        ``str`` obs column name, or ``None``.

        Examples
        --------
        >>> obj.get_idents()
        """
        from sctidy.workflows.samples_workflow import get_idents
        return get_idents(self)

    @single_threaded
    def set_workflow(self, workflow, *, inplace=False) -> 'sctidy_object':
        """Choose the workflow (``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``) that
        routed methods follow when their route arguments are None.

        Method form of ``sctidy.workflows.samples_workflow.set_workflow`` applied to this object.

        Parameters
        ----------
        workflow : required
            ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the workflow recorded (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_workflow('seurat_default')
        """
        from sctidy.workflows.samples_workflow import set_workflow
        return set_workflow(self, workflow, inplace=inplace)

    def get_workflow(self):
        """Active workflow: the one set with ``set_workflow``, else ``'sctidy'``.

        Returns
        -------
        ``str``: ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.

        Examples
        --------
        >>> obj.get_workflow()
        """
        from sctidy.workflows.samples_workflow import get_workflow
        return get_workflow(self)

    @single_threaded
    def set_species(self, species, *, inplace=False) -> 'sctidy_object':
        """Record the species (``'human'`` or ``'mouse'``) read by species-dependent methods.

        Method form of ``sctidy.workflows.samples_workflow.set_species`` applied to this object.

        Parameters
        ----------
        species : required
            ``'human'`` or ``'mouse'``; Ensembl gene IDs of the other species raise.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the species recorded (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_species('mouse')
        """
        from sctidy.workflows.samples_workflow import set_species
        return set_species(self, species, inplace=inplace)

    def get_species(self):
        """Species recorded with ``set_species`` (or by ``load_samples``), else None.

        Returns
        -------
        ``'human'``, ``'mouse'`` or ``None``.

        Examples
        --------
        >>> obj.get_species()
        """
        from sctidy.workflows.samples_workflow import get_species
        return get_species(self)

    @single_threaded
    def set_default_source(self,source,*,inplace=False) -> 'sctidy_object':
        """Registers the default expression source used by ``expression()`` and by methods called
        without ``source``.

        Parameters
        ----------
        source : required
            ``'X'``, ``'raw'`` or ``'layer:<name>'``; the matrix must exist.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the default registered (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_default_source('layer:lognorm')
        """
        if not isinstance(inplace,bool): raise TypeError('inplace must be bool')
        if source=='X': exists=self._adata.X is not None
        elif source=='raw': exists=self._adata.raw is not None
        elif isinstance(source,str) and source.startswith('layer:'): exists=source[6:] in self._adata.layers
        else: exists=False
        if not exists: raise ValueError(f'source {source!r} has no physical matrix')
        r=_record(self._adata); sources=_mapping(r,'sources'); _mapping(r,'defaults')
        if source in sources and not isinstance(sources[source],dict): raise ValueError(f'invalid source registration for {source!r}')
        target = self if inplace else _metadata_copy(self._adata)   # matrices shared read-only
        q = _record(target._adata)
        root = dict(q)
        if not root:
            root = {'schema_version': _registry.SCHEMA_VERSION, 'sources':{}, 'reductions':{}, 'defaults':{}}
        else:
            root.setdefault('schema_version', _registry.SCHEMA_VERSION); root.setdefault('sources',{}); root.setdefault('reductions',{}); root.setdefault('defaults',{})
        root['sources'].setdefault(source, {'kind':'unknown'})
        root['defaults']['source'] = source
        _registry.update_root(target._adata, root)
        return target

    @single_threaded
    def set_default_sample(self, column, *, inplace=False) -> 'sctidy_object':
        """Records the obs column used by methods called with ``sample_column=None``.

        Parameters
        ----------
        column : required
            Existing ``obs`` column of sample IDs.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        ``sctidy_object`` with the default registered (``self`` when ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_default_sample('sample')
        """
        if not isinstance(inplace, bool): raise TypeError('inplace must be bool')
        if not isinstance(column, str) or column not in self._adata.obs:
            raise ValueError(f'column {column!r} must name an existing obs column')
        _mapping(_record(self._adata), 'defaults')
        target = self if inplace else _metadata_copy(self._adata)
        _registry.set_field(target._adata, 'sample', column, section=_registry.DEFAULTS, on_malformed='raise')
        _registry.update_root(target._adata, {'schema_version': _registry.SCHEMA_VERSION}, overwrite=False)
        return target

    @single_threaded
    def summarize_celltype_state_expression(self, *, source=None, group_1, group_2,
            cell_type_column=None, state_column, sample_column=None, expression_scale,
            normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000, invert=False):
        """Return descriptive expression tables without changing this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative linear expression.
            ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
        group_1 : required
            Two values ``(cell_type, state)`` defining group 1 (strings, booleans or finite
            numbers; typed matching).
        group_2 : required
            Two values ``(cell_type, state)`` defining group 2.
        cell_type_column : default None
            ``obs`` column with cell-type labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        state_column : required
            ``obs`` column with state labels.
        sample_column : default None
            ``obs`` column with sample IDs for per-sample means. ``None`` uses the default sample
            column (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on
            reading), else the only one of ``sample_id``, ``sample``, ``orig.ident``,
            ``orig_ident`` in ``obs``; when there is none or several, or that column is already
            used by another role, sample counts are unknown (diagnostic ``sample_labels_unknown``).
        expression_scale : required
            Must be ``'linear_nonnegative'``.
        normalization_method : required
            ``'none'`` (requires ``size_factor_column=None``) or ``'size_factor'`` (divide each
            cell by its size factor).
        size_factor_column : required
            ``obs`` column with positive finite size factors, or ``None`` with
            ``normalization_method='none'``.
        pseudocount : required
            Finite non-negative value added to means before ``log2``; with 0, zero means give
            infinite or undefined effects flagged in ``effect_status``.
        feature_ids : default None
            Unique feature IDs to include (kept in source order); ``None`` uses all source
            features.
        max_values : default 1000000
            Positive integer cap on output table values (5 per feature, plus 5 per feature per
            sample-group); exceeding it raises.
        invert : default False
            Keep the complement of each supplied selection in original order: ``feature_ids`` on
            the source feature axis. Empty lists and all-false masks keep all; repeated exclusions
            count once. Selecting an entire axis or supplying no selection raises ``ValueError``.

        Returns
        -------
        ``dict`` with ``'statistics'`` (``feature_id``, ``mean_group_1``, ``mean_group_2``,
        ``log2_fc``, ``effect_status``), ``'sample_statistics'``, ``'group_info'``,
        ``'diagnostics'`` and ``'parameters'`` (all DataFrames).

        Examples
        --------
        >>> comparison = obj.summarize_celltype_state_expression(source='layer:counts', group_1=('T cell', 'stim'), group_2=('T cell', 'ctrl'), cell_type_column='celltype', state_column='condition', sample_column='sample', expression_scale='linear_nonnegative', normalization_method='none', size_factor_column=None, pseudocount=1)
        """
        from sctidy.stats.expression_comparison import summarize_celltype_state_expression
        return summarize_celltype_state_expression(self, source=source, group_1=group_1,
            group_2=group_2, cell_type_column=cell_type_column, state_column=state_column,
            sample_column=sample_column, expression_scale=expression_scale,
            normalization_method=normalization_method, size_factor_column=size_factor_column,
            pseudocount=pseudocount, feature_ids=feature_ids, max_values=max_values, invert=invert)

    @single_threaded
    def summarize_state_expression(self, *, source=None, state_values, state_column,
            sample_column=None, expression_scale, normalization_method, size_factor_column,
            pseudocount, feature_ids=None, max_values=1000000, invert=False):
        """Return cell-weighted pooled and observed sample/group means.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative linear expression.
            ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
        state_values : required
            Two distinct state values: group 1 and group 2.
        state_column : required
            ``obs`` column with state labels.
        sample_column : default None
            ``obs`` column with sample IDs. ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; when there is none or several, or that column is already used by another role,
            sample counts are unknown (diagnostic ``sample_labels_unknown``).
        expression_scale : required
            Must be ``'linear_nonnegative'``.
        normalization_method : required
            ``'none'`` or ``'size_factor'``.
        size_factor_column : required
            ``obs`` column with positive size factors, or ``None`` with
            ``normalization_method='none'``.
        pseudocount : required
            Finite non-negative value added to means before ``log2``.
        feature_ids : default None
            Unique feature IDs to include; ``None`` uses all source features.
        max_values : default 1000000
            Positive integer cap on output table values.
        invert : default False
            Keep the complement of each supplied selection in original order: ``feature_ids`` on
            the source feature axis. Empty lists and all-false masks keep all; repeated exclusions
            count once. Selecting an entire axis or supplying no selection raises ``ValueError``.

        Returns
        -------
        ``dict`` with ``'statistics'``, ``'sample_statistics'``, ``'group_info'``,
        ``'diagnostics'`` and ``'parameters'``.

        Examples
        --------
        >>> comparison = obj.summarize_state_expression(source='layer:counts', state_values=('stim', 'ctrl'), state_column='condition', sample_column='sample', expression_scale='linear_nonnegative', normalization_method='none', size_factor_column=None, pseudocount=1)
        """
        from sctidy.stats.expression_comparison import summarize_state_expression
        return summarize_state_expression(self, source=source, state_values=state_values,
            state_column=state_column, sample_column=sample_column,
            expression_scale=expression_scale, normalization_method=normalization_method,
            size_factor_column=size_factor_column, pseudocount=pseudocount,
            feature_ids=feature_ids, max_values=max_values, invert=invert)

    @single_threaded
    def summarize_cluster_transitions(self, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1),
                                      sample_column=None, leave_one_out=False):
        """Read-only native nodes/edges tables; see sc_cluster_visualization.

        Parameters
        ----------
        prefix : default 'scanpy_leiden_res_'
            Prefix of the clustering columns; e.g. ``'seurat_leiden_igraph_res_'`` for
            ``find_clusters(route='seurat')`` output under the ``'sctidy'`` workflow. Columns
            without a resolution token are ignored.
        reduction : default 'umap'
            Embedding in ``obsm`` (resolved like other scTidy reductions) used for node positions.
        dims : default (0, 1)
            Two distinct zero-based embedding dimensions; values must be finite.
        sample_column : default None
            Optional obs column of complete, nonblank string sample or donor IDs.
        leave_one_out : default False
            Require ``sample_column`` and subtract each unit from fixed intersections and their
            source and target sizes.

        Returns
        -------
        ``ClusterTransitions`` with ``nodes`` (``node_id``, ``column``, ``resolution``,
        ``cluster``, ``label``, ``n_cells``, ``x``, ``y``) and ``edges`` (``source``, ``target``,
        ``n_shared``, ``outgoing_proportion``, ``incoming_proportion``). With ``sample_column``,
        both tables include ``n_samples``, ``max_sample_fraction`` and ``top_sample`` (missing for
        ties). With ``leave_one_out=True``, a dict holds this object under ``result`` and a
        ``leave_one_out`` table with both proportions per observed edge and omitted unit.

        Examples
        --------
        >>> transitions = obj.summarize_cluster_transitions(prefix='seurat_leiden_igraph_res_', reduction='umap')
        """
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions
        return summarize_cluster_transitions(self, prefix=prefix, reduction=reduction, dims=dims,
                                             sample_column=sample_column, leave_one_out=leave_one_out)

    @single_threaded
    def plot_clustree_overlay(self, *, prefix='seurat_leiden_igraph_res_', reduction='umap',
                                  components=(0, 1), library_column=None, resolutions=None,
            title='Clustering resolution overlay', axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300, **plot_options):
        """prepare_clustree_overlay then plot_clustree_overlay; returns the plot.

        Parameters
        ----------
        prefix : default 'seurat_leiden_igraph_res_'
            Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
            matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
            ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters,
            ``'scanpy_leiden_res_'`` for the Scanpy route). At least two are required.
        reduction : default 'umap'
            Embedding name (``'umap'`` reads ``obsm['X_umap']``).
        components : default (0, 1)
            Two zero-based embedding components used as x and y.
        library_column : default None
            Optional ``obs`` column checked to contain exactly one non-missing library; ``None``
            means the caller asserts a single library.
        resolutions : default None
            Resolutions to draw: one number or a sequence of unique numbers, each matching a
            ``<prefix><r>`` column (``0.8`` selects ``<prefix>0_8``); an unknown value raises and
            lists the available ones. ``None`` uses every matching column (at least two). Each
            resolution keeps the colour it has among all matching columns, so a selection does not
            recolour it.
        title : default 'Clustering resolution overlay'
            Optional main title. Feature titles remain on multi-panel plots.
        axis_labels : default True
            Set to False to hide axis titles, ticks and tick labels without changing limits.
        legend_position : default 'right'
            Position of visible legends (right, left, top, bottom or none). Hidden panel guides
            stay hidden.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.
        **plot_options
            Forwarded to ``plot_clustree_overlay``.

        Returns
        -------
        the clustree overlay plot (as ``plot_clustree_overlay``).

        Examples
        --------
        >>> plot = obj.plot_clustree_overlay(prefix='seurat_leiden_igraph_res_', reduction='umap', label_nodes=False)
        >>> plot = obj.plot_clustree_overlay(prefix='seurat_leiden_igraph_res_', reduction='umap', label_nodes=False, show=False, save='figure.png')
        """
        from sctidy.clustering.clustree_plotting import plot_clustree_overlay, prepare_clustree_overlay
        prepared = prepare_clustree_overlay(self, prefix=prefix, reduction=reduction,
                                            components=components, library_column=library_column,
                                            resolutions=resolutions)
        return plot_clustree_overlay(prepared, **plot_options,
                title=title, axis_labels=axis_labels, legend_position=legend_position, figsize=figsize, show=show, save=save, dpi=dpi)

    @single_threaded
    def plot_clustree(self, *, prefix='seurat_leiden_igraph_res_', resolutions=None,
                      prop_filter=0.1, count_filter=0, node_size_range=(4, 15), node_text_size=3,
                      edge_width=1.5, edge_arrow=True, edge_arrow_ends='last',
                      highlight_core=False, show_axis=False, title=None, base_size=11,
            axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300):
        """Clustree tree of this object's clusterings in one call (``clustree::clustree``):
        ``prepare_clustree`` then ``plot_clustree``; returns the figure.

        Parameters
        ----------
        prefix : default 'seurat_leiden_igraph_res_'
            Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
            matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
            ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters,
            ``'scanpy_leiden_res_'`` for the Scanpy route).
        resolutions : default None
            Resolutions to draw: one number or a sequence of unique numbers, each matching a
            ``<prefix><r>`` column (``0.8`` selects ``<prefix>0_8``); an unknown value raises and
            lists the available ones. ``None`` uses every matching column (at least two). Each
            resolution keeps the colour it has among all matching columns, so a selection does not
            recolour it.
        prop_filter : default 0.1
            Value in [0, 1]; edges are kept only when ``incoming_proportion`` is strictly greater
            (as clustree). It changes the core edges and so the layout.
        count_filter : default 0
            Nonnegative number; edges are kept only when the overlap ``n`` is strictly greater.
        node_size_range : default (4, 15)
            Positive increasing ``(min, max)`` node size range.
        node_text_size : default 3
            Positive size of the cluster label in each node (ggplot2 mm units).
        edge_width : default 1.5
            Positive edge line width.
        edge_arrow : default True
            Bool; draw arrowheads on the edges.
        edge_arrow_ends : default 'last'
            ``'last'``, ``'first'`` or ``'both'``: which end of an edge gets the arrowhead.
        highlight_core : default False
            Bool; draw core edges twice as wide.
        show_axis : default False
            Bool; show the resolutions on the y axis, titled with the prefix.
        title : default None
            Optional plot title.
        base_size : default 11
            Positive base font size of ``theme_graph``.
        axis_labels : default True
            Set to False to hide axis titles, ticks and tick labels without changing limits.
        legend_position : default 'right'
            Position of visible legends (right, left, top, bottom or none). Hidden panel guides
            stay hidden.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.

        Returns
        -------
        plotnine ``ggplot``, with the ``prepare_clustree`` result attached as ``.prepared``.

        Examples
        --------
        >>> fig = obj.plot_clustree(prefix='seurat_louvain_res_', resolutions=[0.2, 0.4, 0.8])
        >>> fig = obj.plot_clustree(prefix='seurat_louvain_res_', resolutions=[0.2, 0.4, 0.8], show=False, save='figure.png')
        """
        from sctidy.core.plot_data import _make_plot_data
        from sctidy.clustering.clustree_plotting import plot_clustree, prepare_clustree
        prepared = prepare_clustree(self, prefix=prefix, resolutions=resolutions,
                                    prop_filter=prop_filter, count_filter=count_filter)
        figure = plot_clustree(prepared, node_size_range=node_size_range,
                               node_text_size=node_text_size, edge_width=edge_width,
                               edge_arrow=edge_arrow, edge_arrow_ends=edge_arrow_ends,
                               highlight_core=highlight_core, show_axis=show_axis, title=title,
                               base_size=base_size,
                axis_labels=axis_labels, legend_position=legend_position, figsize=figsize, show=show, save=save, dpi=dpi)
        figure.prepared = _make_plot_data(prepared, 'prepare_clustree')   # data behind the figure
        return figure

    @single_threaded
    def prepare_umap(self, *, reduction='umap', cell_type_column=None, features=None,
                            source=None, split_by=None, split_levels=None, filter_unassigned=False,
                            order=True, facet_column=None):
        """UMAP plot data for this object; draw it with ``.plot_umap()``.

        Parameters
        ----------
        reduction : default 'umap'
            Lowercase reduction name (``'umap'`` reads ``obsm['X_umap']``); the first two
            dimensions are used.
        cell_type_column : default None
            Categorical ``obs`` column to colour by; exactly one of this and ``features`` is
            required.
        features : default None
            One feature name (continuous colouring) or a sequence of names, which returns one
            prepared panel per feature.
        source : default None
            Source of gene features: ``'X'``, ``'raw'`` or ``'layer:<key>'``; ``'obs'`` reads a
            numeric non-boolean real ``obs`` column (complex columns are rejected). ``None`` picks
            the one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object);
            among several the object default (``set_default_source``) chooses; several without a
            usable default raise rather than falling back to obs when the feature is on a candidate
            axis. A feature missing from that source's feature axis but present as a numeric
            non-boolean real ``obs`` column uses ``'obs'`` (with no registered expression source
            only when the feature is not in ``var_names`` or ``raw.var_names``); a name in both
            uses the expression source with a warning when the obs column is numeric non-boolean
            real (categorical, boolean or complex obs columns do not warn); a categorical ``obs``
            column raises and should be passed as ``cell_type_column``; duplicate obs column names
            raise when obs is needed and unknown features raise. With several features each panel
            resolves independently when ``source=None``.
        split_by : default None
            ``obs`` column defining facet panels; ``True`` means ``'sample_id'``. Split labels of
            selected cells must be non-missing and non-empty.
        split_levels : default None
            Panels to keep and their order (requires ``split_by``); otherwise first appearance or
            ``facet_column`` levels.
        filter_unassigned : default False
            Bool; exclude missing/empty categories instead of labelling them ``'unassigned'``.
        order : default True
            Bool; for continuous features, sort cells by value so higher values are drawn last.
        facet_column : default None
            Categorical ``obs`` column with non-missing labels; sets ``split_by`` to it (a given
            ``split_by`` must match) and orders panels by its levels.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_umap`` result).

        Examples
        --------
        >>> fig = obj.prepare_umap(cell_type_column='seurat_louvain_res_0_5').plot_umap()
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.plotting.embedding_plotting import prepare_umap
        return make_plot_data(prepare_umap(
            self, reduction=reduction, cell_type_column=cell_type_column, features=features,
            source=source, split_by=split_by, split_levels=split_levels,
            filter_unassigned=filter_unassigned, order=order, facet_column=facet_column),
            'prepare_umap')

    @single_threaded
    def prepare_dotplot(self, *, source=None, cell_type_column=None, features=None,
                               additional_features=None, group_order=None, input_scale='log1p',
                               scale=True, scale_min=0, scale_max=2.5, sort_by_percent=True,
                               facet_column=None, feature_label=None):
        """Dot-plot table for this object; draw it with ``.plot_dotplot()``.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with non-negative expression on the declared
            ``input_scale``. ``None`` picks the one source registered as natural-log1p normalized
            in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none; only with ``input_scale='log1p'``.
        cell_type_column : default None
            ``obs`` column with group labels; string groups are ordered by C-locale sort,
            categorical groups by category order. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        features : default None
            Sequence of feature IDs, or a mapping panel name -> feature IDs (named panels);
            duplicates are removed as R ``unique()``.
        additional_features : default None
            Extra feature IDs; with named panels they form a final panel named ``''``.
        group_order : default None
            Groups to keep, in order; other groups (and cells with missing labels) are dropped with
            a warning before aggregation. Without it, missing labels are rejected.
        input_scale : default 'log1p'
            ``'log1p'`` or ``'linear'``.
        scale : default True
            Bool; standardise ``log1p(avg_exp)`` per gene across groups. Skipped with a warning
            when only one group/combination is retained.
        scale_min : default 0
            Lower clip of the scaled colour value; must be below ``scale_max``.
        scale_max : default 2.5
            Upper clip of the scaled colour value.
        sort_by_percent : default True
            Bool; order features (within panels) by decreasing maximum ``pct_exp``.
        facet_column : default None
            Optional categorical ``obs`` column with non-missing labels; summaries are computed per
            observed group x facet combination (column ``plot_facet``).
        feature_label : default None
            Optional column on the source feature axis used as display text (``feature_label``
            column; blank falls back to the ID, duplicates get an `` [ID]`` suffix).

        Returns
        -------
        ``sctidy_plot_table`` (the ``prepare_dotplot`` result).

        Examples
        --------
        >>> fig = obj.prepare_dotplot(source='layer:lognorm', cell_type_column='seurat_louvain_res_0_5', features=['CD3E', 'MS4A1']).plot_dotplot()
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.plotting.dotplot import prepare_dotplot
        return make_plot_data(prepare_dotplot(
            self, source=source, cell_type_column=cell_type_column, features=features,
            additional_features=additional_features, group_order=group_order,
            input_scale=input_scale, scale=scale, scale_min=scale_min, scale_max=scale_max,
            sort_by_percent=sort_by_percent, facet_column=facet_column,
            feature_label=feature_label), 'prepare_dotplot')

    @single_threaded
    def prepare_sc_violin(self, *, source=None, features, groupby=None, group_order=None,
                              facet_column=None):
        """Violin-plot table for this object; draw it with ``.plot_sc_violin()``.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` for genes, or ``'obs'`` for numeric metadata
            features. ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none; metadata features still need ``source='obs'``.
        features : required
            Feature IDs (or ``obs`` column names with ``source='obs'``); must differ from
            ``groupby``.
        groupby : default None
            ``obs`` column with group labels (whitespace stripped; empty labels excluded). Groups
            are sorted. ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``,
            set by ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when
            none is recorded.
        group_order : default None
            Groups to place first in this order; others follow.
        facet_column : default None
            Optional categorical ``obs`` column (non-missing labels) added as ``facet_value``.

        Returns
        -------
        ``sctidy_plot_table`` (the ``prepare_sc_violin`` result).

        Examples
        --------
        >>> fig = obj.prepare_sc_violin(source='layer:lognorm', features=['CD3E'], groupby='seurat_louvain_res_0_5').plot_sc_violin()
        """
        from sctidy.plotting.expression_violin import prepare_sc_violin
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        return make_plot_data(prepare_sc_violin(
            self, source=source, features=features, groupby=groupby, group_order=group_order,
            facet_column=facet_column), 'prepare_sc_violin')

    @single_threaded
    def prepare_spatial(self, *, coordinate_key=None, coordinate_columns=None,
                               cell_type_column=None, features=None, source=None, split_by=None,
                               max_cell_count=200000, random_seed=42, order=False,
                               library_column=None, image_mapping=None, facet_column=None,
                               visium=None):
        """Spatial plot data for this object; draw it with ``.plot_spatial()``.

        Parameters
        ----------
        coordinate_key : default None
            ``obsm`` key whose first two columns are x then y. Give at most one of
            ``coordinate_key`` or ``coordinate_columns``; with neither, ``obsm['spatial']`` is used
            (where the scTidy spatial readers store coordinates). With ``visium``, must hold
            full-resolution pixel coordinates (column, row).
        coordinate_columns : default None
            Two ``obs`` column names (x then y).
        cell_type_column : default None
            ``obs`` column for a categorical colour plot. Exactly one of ``cell_type_column`` or
            ``features`` is required.
        features : default None
            Feature name or list of names for continuous colour plots; one panel per feature.
        source : default None
            With ``features``: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'`` (read features as
            numeric ``obs`` columns); ``None`` picks the one source registered as natural-log1p
            normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none. Must be ``None`` for
            categorical plots.
        split_by : default None
            Optional ``obs`` column whose values define facets (missing values kept in a final "NA"
            facet); levels are categories, or sorted labels for strings.
        max_cell_count : default 200000
            Positive integer; when there are more observations, this many are sampled with the
            R-compatible RNG. ``None`` disables sampling.
        random_seed : default 42
            Integer in 0..2147483647 for the sampling RNG.
        order : default False
            Bool stored in the result; when ``True``, drawing stably sorts points by feature value.
            Rejected on the Visium path.
        library_column : default None
            ``obs`` column of library IDs; used together with ``image_mapping`` for multiple
            libraries/images.
        image_mapping : default None
            Mapping ``{image_id: {'library', 'coordinate_unit', 'y_direction' ('up'/'down'),
            optional 'image', 'image_extent'}}`` covering every observed library; coordinates are
            never transformed or combined.
        facet_column : default None
            Categorical ``obs`` column with nonmissing nonblank labels; sets ``split_by`` to this
            column (a given ``split_by`` must match) and orders facets by its levels.
        visium : default None
            Dict ``{'library_id': key of uns['spatial'], 'image_scale': 'lowres' or 'hires',
            'pt_size_factor': ...}`` selecting the native Seurat image path for one Visium library;
            ``order`` and ``image_mapping`` are rejected there.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_spatial`` result).

        Examples
        --------
        >>> fig = obj.prepare_spatial(cell_type_column='seurat_louvain_res_0_5').plot_spatial()
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.spatial.spatial_plots import prepare_spatial
        return make_plot_data(prepare_spatial(
            self, coordinate_key=coordinate_key, coordinate_columns=coordinate_columns,
            cell_type_column=cell_type_column, features=features, source=source,
            split_by=split_by, max_cell_count=max_cell_count, random_seed=random_seed,
            order=order, library_column=library_column, image_mapping=image_mapping,
            facet_column=facet_column, visium=visium), 'prepare_spatial')

    @single_threaded
    def prepare_clustree_overlay(self, *, prefix='seurat_leiden_igraph_res_', reduction='umap',
                                 components=(0, 1), library_column=None, resolutions=None):
        """Clustree overlay data for this object; draw it with ``.plot_clustree_overlay()``.

        Parameters
        ----------
        prefix : default 'seurat_leiden_igraph_res_'
            Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
            matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
            ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters,
            ``'scanpy_leiden_res_'`` for the Scanpy route). At least two are required.
        reduction : default 'umap'
            Embedding name (``'umap'`` reads ``obsm['X_umap']``).
        components : default (0, 1)
            Two zero-based embedding components used as x and y.
        library_column : default None
            Optional ``obs`` column checked to contain exactly one non-missing library; ``None``
            means the caller asserts a single library.
        resolutions : default None
            Resolutions to draw: one number or a sequence of unique numbers, each matching a
            ``<prefix><r>`` column (``0.8`` selects ``<prefix>0_8``); an unknown value raises and
            lists the available ones. ``None`` uses every matching column (at least two). Each
            resolution keeps the colour it has among all matching columns, so a selection does not
            recolour it.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_clustree_overlay`` result).

        Examples
        --------
        >>> fig = obj.prepare_clustree_overlay(prefix='seurat_leiden_igraph_res_').plot_clustree_overlay()
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.clustering.clustree_plotting import prepare_clustree_overlay
        return make_plot_data(prepare_clustree_overlay(
            self, prefix=prefix, reduction=reduction, components=components,
            library_column=library_column, resolutions=resolutions), 'prepare_clustree_overlay')

    @single_threaded
    def prepare_clustree(self, *, prefix='seurat_leiden_igraph_res_', resolutions=None,
                         prop_filter=0.1, count_filter=0):
        """Clustree graph and tree layout for this object; draw it with ``.plot_clustree()``.

        Parameters
        ----------
        prefix : default 'seurat_leiden_igraph_res_'
            Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
            matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
            ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters,
            ``'scanpy_leiden_res_'`` for the Scanpy route).
        resolutions : default None
            Resolutions to draw: one number or a sequence of unique numbers, each matching a
            ``<prefix><r>`` column (``0.8`` selects ``<prefix>0_8``); an unknown value raises and
            lists the available ones. ``None`` uses every matching column (at least two). Each
            resolution keeps the colour it has among all matching columns, so a selection does not
            recolour it.
        prop_filter : default 0.1
            Value in [0, 1]; edges are kept only when ``incoming_proportion`` is strictly greater
            (as clustree). It changes the core edges and so the layout.
        count_filter : default 0
            Nonnegative number; edges are kept only when the overlap ``n`` is strictly greater.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_clustree`` result).

        Examples
        --------
        >>> fig = obj.prepare_clustree(prefix='seurat_louvain_res_').plot_clustree()
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.clustering.clustree_plotting import prepare_clustree
        return make_plot_data(prepare_clustree(
            self, prefix=prefix, resolutions=resolutions, prop_filter=prop_filter,
            count_filter=count_filter), 'prepare_clustree')

    @single_threaded
    def prepare_cell_type_percentage(self, groupby='sample_id', cell_type_column='celltype',
                                            *, group_order=None, cell_type_order=None,
                                            facet_column=None):
        """Cell-type percentages from this object's ``obs``; draw with
        ``.plot_cell_type_percentage()``.

        Parameters
        ----------
        groupby : default 'sample_id'
            Non-empty name of the grouping column (bars).
        cell_type_column : default 'celltype'
            Non-empty name of the cell-type column (stack categories).
        group_order : default None
            Optional non-empty unique string(s) moved to the front of the group levels (otherwise
            first-appearance order); unobserved names are ignored.
        cell_type_order : default None
            Same as ``group_order``, for cell-type levels.
        facet_column : default None
            Optional existing column of non-missing, non-blank labels used as facets; levels follow
            category order for categoricals, otherwise first appearance.

        Returns
        -------
        ``sctidy_plot_dict`` (the ``prepare_cell_type_percentage`` result).

        Examples
        --------
        >>> fig = obj.prepare_cell_type_percentage('sample_id', 'seurat_louvain_res_0_5').plot_cell_type_percentage()
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.stats.composition_plotting import prepare_cell_type_percentage
        return make_plot_data(prepare_cell_type_percentage(
            self._adata.obs, groupby, cell_type_column, group_order=group_order,
            cell_type_order=cell_type_order, facet_column=facet_column),
            'prepare_cell_type_percentage')

    def get_colors(self, column, *, palette='hue', rev=False, levels=None):
        """Map the categories of this object's ``obs`` ``column`` to ``sctidy_palette`` colours, as
        ``get_colors(obj.adata, column, ...)``; returns a ``{label: '#RRGGBB'}`` dict for ``color_values=``.

        Parameters
        ----------
        column : required
            Name of a discrete ``obs`` column (string, categorical or boolean).
        palette : default 'hue'
            Palette name passed to ``sctidy_palette``. The default is ``'hue'``; this helper does
            not follow ``set_default_palette`` (pass ``palette=get_default_palette()`` or use
            ``category_colors`` for the global default). ``'topic_regulatory'`` is the first ``n``
            of 15 anchors, then equally spaced linear sRGB interpolation for ``n > 15``. Fixed-size
            palettes raise above their maximum.
        rev : default False
            Bool; reverse the palette before assigning colours.
        levels : default None
            Optional complete ordered label sequence (unique, non-missing, non-empty). Colours
            follow this order and the full set is returned even when the data holds only a subset;
            every observed non-missing label must appear in it, otherwise ``ValueError``.

        Returns
        -------
        ``dict`` mapping each label to an uppercase ``#RRGGBB`` string, in assignment order.

        Examples
        --------
        >>> colors = obj.get_colors('celltype', palette='Set1')
        """
        from sctidy.plotting.palettes import get_colors
        return get_colors(self._adata, column, palette=palette, rev=rev, levels=levels)

    @single_threaded
    def plot_umap(self, *, reduction='umap', cell_type_column=None, features=None, source=None,
                        split_by=None, split_levels=None, filter_unassigned=False, order=True,
                        facet_column=None, point_size=0.5, point_alpha=0.6, color_values=None,
                        expression_range=None, expression_colors=None, label_repel=True,
                        show_counts=True, count_position=25, count_size=3.2, axis_labels=True,
                        facet_n_columns=None, legend_position='top', plot_n_columns=None,
            title=None, figsize=None, show=True, save=None, dpi=300):
        """UMAP (or another two-dimensional reduction) of this object in one call: ``prepare_umap``
        then ``plot_umap``; returns the figure.

        Parameters
        ----------
        reduction : default 'umap'
            Lowercase reduction name (``'umap'`` reads ``obsm['X_umap']``); the first two
            dimensions are used.
        cell_type_column : default None
            Categorical ``obs`` column to colour by; exactly one of this and ``features`` is
            required.
        features : default None
            One feature name (continuous colouring) or a sequence of names, which returns one
            prepared panel per feature.
        source : default None
            Source of gene features: ``'X'``, ``'raw'`` or ``'layer:<key>'``; ``'obs'`` reads a
            numeric non-boolean real ``obs`` column (complex columns are rejected). ``None`` picks
            the one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object);
            among several the object default (``set_default_source``) chooses; several without a
            usable default raise rather than falling back to obs when the feature is on a candidate
            axis. A feature missing from that source's feature axis but present as a numeric
            non-boolean real ``obs`` column uses ``'obs'`` (with no registered expression source
            only when the feature is not in ``var_names`` or ``raw.var_names``); a name in both
            uses the expression source with a warning when the obs column is numeric non-boolean
            real (categorical, boolean or complex obs columns do not warn); a categorical ``obs``
            column raises and should be passed as ``cell_type_column``; duplicate obs column names
            raise when obs is needed and unknown features raise. With several features each panel
            resolves independently when ``source=None``.
        split_by : default None
            ``obs`` column defining facet panels; ``True`` means ``'sample_id'``. Split labels of
            selected cells must be non-missing and non-empty.
        split_levels : default None
            Panels to keep and their order (requires ``split_by``); otherwise first appearance or
            ``facet_column`` levels.
        filter_unassigned : default False
            Bool; exclude missing/empty categories instead of labelling them ``'unassigned'``.
        order : default True
            Bool; for continuous features, sort cells by value so higher values are drawn last.
        facet_column : default None
            Categorical ``obs`` column with non-missing labels; sets ``split_by`` to it (a given
            ``split_by`` must match) and orders panels by its levels.
        point_size : default 0.5
            Non-negative point size.
        point_alpha : default 0.6
            Point alpha in (0, 1].
        color_values : default None
            Categorical only: mapping category -> colour (partial; others use the global default
            categorical palette, ``'hue'`` unless changed with ``set_default_palette``) or a
            sequence with at least one colour per level.
        expression_range : default None
            Continuous only: finite increasing ``(low, high)`` colour limits; out-of-range values
            are squished.
        expression_colors : default None
            Continuous only: at least two colours for the gradient (default viridis).
        label_repel : default True
            Bool; draw median group labels (categorical; skipped for ``reduction='spatial'``).
        show_counts : default True
            Bool; draw one multi-line count/percent block per panel (categorical).
        count_position : default 25
            Offset subtracted from the maximum x coordinate to place the count block.
        count_size : default 3.2
            Positive text size of the count/percent block (ggplot2 mm units, as
            ``geom_text(size=)``; 3.2 is about 9 pt).
        axis_labels : default True
            Bool; show axis titles from ``dim_names``.
        facet_n_columns : default None
            Positive integer columns for split panels (default ``min(4, n_panels)``).
        legend_position : default 'top'
            ``'top'``, ``'bottom'``, ``'left'``, ``'right'`` or ``'none'``.
        plot_n_columns : default None
            Positive integer panels per row for multi-feature input (default ``min(4,
            n_features)``).
        title : default None
            Optional whole-figure title above the feature titles on multi-panel UMAP plots.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.

        Returns
        -------
        plotnine ``ggplot``, or a plotnine composition of titled panels for multi-feature input,
        with the ``prepare_umap`` result attached as ``.prepared``; the attribute is kept by ``+``
        (e.g. ``fig + theme_bw()``).

        Examples
        --------
        >>> fig = obj.plot_umap(cell_type_column='seurat_leiden_igraph_res_0_5', point_size=1)
        >>> fig = obj.plot_umap(cell_type_column='seurat_leiden_igraph_res_0_5', point_size=1, show=False, save='figure.png')
        """
        from sctidy.core.plot_data import _make_plot_data
        from sctidy.plotting.embedding_plotting import plot_umap, prepare_umap
        prepared = prepare_umap(self, reduction=reduction, cell_type_column=cell_type_column,
                                features=features, source=source, split_by=split_by,
                                split_levels=split_levels, filter_unassigned=filter_unassigned,
                                order=order, facet_column=facet_column)
        figure = plot_umap(prepared, point_size=point_size, point_alpha=point_alpha,
                           color_values=color_values, expression_range=expression_range,
                           expression_colors=expression_colors, label_repel=label_repel,
                           show_counts=show_counts, count_position=count_position,
                           count_size=count_size, axis_labels=axis_labels, facet_n_columns=facet_n_columns,
                           legend_position=legend_position, plot_n_columns=plot_n_columns,
                title=title, figsize=figsize, show=show, save=save, dpi=dpi)
        figure.prepared = _make_plot_data(prepared, 'prepare_umap')   # data behind the figure
        return figure

    @single_threaded
    def plot_dotplot(self, *, source=None, cell_type_column=None, features=None, additional_features=None,
                           group_order=None, input_scale='log1p', scale=True, scale_min=0,
                           scale_max=2.5, sort_by_percent=True, facet_column=None,
                           feature_label=None, point_size=10, legend_position='right',
                           x_axis_text_angle=45, x_axis_text_size=12, y_axis_text_size=12,
                           strip_text_size=11.7, title=None,
                           color_values=('#D3D3D3', '#0000FF'),
            axis_labels=True, figsize=None, show=True, save=None, dpi=300):
        """Seurat-style dot plot of this object in one call: ``prepare_dotplot`` then
        ``plot_dotplot``; returns the figure.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with non-negative expression on the declared
            ``input_scale``. ``None`` picks the one source registered as natural-log1p normalized
            in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none; only with ``input_scale='log1p'``.
        cell_type_column : default None
            ``obs`` column with group labels; string groups are ordered by C-locale sort,
            categorical groups by category order. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        features : default None
            Sequence of feature IDs, or a mapping panel name -> feature IDs (named panels);
            duplicates are removed as R ``unique()``.
        additional_features : default None
            Extra feature IDs; with named panels they form a final panel named ``''``.
        group_order : default None
            Groups to keep, in order; other groups (and cells with missing labels) are dropped with
            a warning before aggregation. Without it, missing labels are rejected.
        input_scale : default 'log1p'
            ``'log1p'`` or ``'linear'``.
        scale : default True
            Bool; standardise ``log1p(avg_exp)`` per gene across groups. Skipped with a warning
            when only one group/combination is retained.
        scale_min : default 0
            Lower clip of the scaled colour value; must be below ``scale_max``.
        scale_max : default 2.5
            Upper clip of the scaled colour value.
        sort_by_percent : default True
            Bool; order features (within panels) by decreasing maximum ``pct_exp``.
        facet_column : default None
            Optional categorical ``obs`` column with non-missing labels; summaries are computed per
            observed group x facet combination (column ``plot_facet``).
        feature_label : default None
            Optional column on the source feature axis used as display text (``feature_label``
            column; blank falls back to the ID, duplicates get an `` [ID]`` suffix).
        point_size : default 10
            Positive maximum dot radius (``scale_radius(range = c(0, point_size))``).
        legend_position : default 'right'
            ``'left'``, ``'right'``, ``'top'``, ``'bottom'`` or ``'none'``.
        x_axis_text_angle : default 45
            Rotation of x-axis feature labels in degrees.
        x_axis_text_size : default 12
            Positive font size (points) of the x-axis feature labels.
        y_axis_text_size : default 12
            Positive font size (points) of the y-axis group labels.
        strip_text_size : default 11.7
            Positive font size (points) of the facet strip labels: the feature-group strips on top
            and, with ``facet_column``, the row strips.
        title : default None
            Optional plot title string.
        color_values : default ('#D3D3D3', '#0000FF')
            At least two valid colours for the gradient (low to high).
        axis_labels : default True
            Set to False to hide axis titles, ticks and tick labels without changing limits.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.

        Returns
        -------
        plotnine ``ggplot``, with the ``prepare_dotplot`` result attached as ``.prepared``; the
        attribute is kept by ``+`` (e.g. ``fig + theme_bw()``).

        Examples
        --------
        >>> fig = obj.plot_dotplot(source='layer:lognorm', cell_type_column='seurat_leiden_igraph_res_0_5', features=['CD3E', 'MS4A1'])
        >>> fig = obj.plot_dotplot(source='layer:lognorm', cell_type_column='seurat_leiden_igraph_res_0_5', features=['CD3E', 'MS4A1'], show=False, save='figure.png')
        """
        from sctidy.core.plot_data import _make_plot_data
        from sctidy.plotting.dotplot import plot_dotplot, prepare_dotplot
        prepared = prepare_dotplot(self, source=source, cell_type_column=cell_type_column,
                                   features=features, additional_features=additional_features,
                                   group_order=group_order, input_scale=input_scale, scale=scale,
                                   scale_min=scale_min, scale_max=scale_max,
                                   sort_by_percent=sort_by_percent, facet_column=facet_column,
                                   feature_label=feature_label)
        figure = plot_dotplot(prepared, point_size=point_size, legend_position=legend_position,
                              x_axis_text_angle=x_axis_text_angle,
                              x_axis_text_size=x_axis_text_size, y_axis_text_size=y_axis_text_size,
                              strip_text_size=strip_text_size, title=title,
                              color_values=color_values,
                axis_labels=axis_labels, figsize=figsize, show=show, save=save, dpi=dpi)
        figure.prepared = _make_plot_data(prepared, 'prepare_dotplot')   # data behind the figure
        return figure

    @single_threaded
    def plot_sc_violin(self, *, source=None, features, groupby=None, group_order=None, facet_column=None,
                             stats=None, point_size=0.02, plot_n_columns=None,
                             p_value_label_offset=0.03, random_seed=42, color_values=None,
                             facet_n_columns=None,
            title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300):
        """Violin plots of this object in one call: ``prepare_sc_violin`` then ``plot_sc_violin``;
        returns the figure.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` for genes, or ``'obs'`` for numeric metadata
            features. ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none; metadata features still need ``source='obs'``.
        features : required
            Feature IDs (or ``obs`` column names with ``source='obs'``); must differ from
            ``groupby``.
        groupby : default None
            ``obs`` column with group labels (whitespace stripped; empty labels excluded). Groups
            are sorted. ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``,
            set by ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when
            none is recorded.
        group_order : default None
            Groups to place first in this order; others follow.
        facet_column : default None
            Optional categorical ``obs`` column (non-missing labels) added as ``facet_value``.
        stats : default None
            Optional result of ``compare_sc_violin_groups`` used for brackets and labels.
        point_size : default 0.02
            Non-negative jitter point size.
        plot_n_columns : default None
            Positive integer plots per row (default ``min(n_features, 3)``).
        p_value_label_offset : default 0.03
            Non-negative label offset as a fraction of the y range.
        random_seed : default 42
            Non-negative 32-bit integer seed for the jitter.
        color_values : default None
            Mapping group -> colour or a colour sequence, resolved against the first feature's
            groups; ``None`` uses the global default categorical palette (``'hue'`` unless changed
            with ``set_default_palette``).
        facet_n_columns : default None
            Positive integer facet panels per row for faceted tables.
        title : default None
            Optional single-panel title. Feature titles remain on multi-panel plots.
        axis_labels : default True
            Set to False to hide axis titles, ticks and tick labels without changing limits.
        legend_position : default 'right'
            Position of visible legends (right, left, top, bottom or none). Hidden panel guides
            stay hidden.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.

        Returns
        -------
        plotnine plot or composition of per-feature plots, with the ``prepare_sc_violin`` result
        attached as ``.prepared``; the attribute is kept by ``+`` (e.g. ``fig + theme_bw()``).

        Examples
        --------
        >>> fig = obj.plot_sc_violin(source='layer:lognorm', features=['CD3E'], groupby='seurat_leiden_igraph_res_0_5')
        >>> fig = obj.plot_sc_violin(source='layer:lognorm', features=['CD3E'], groupby='seurat_leiden_igraph_res_0_5', show=False, save='figure.png')
        """
        from sctidy.core.plot_data import _make_plot_data
        from sctidy.plotting.expression_violin import plot_sc_violin, prepare_sc_violin
        prepared = prepare_sc_violin(self, source=source, features=features, groupby=groupby,
                                     group_order=group_order, facet_column=facet_column)
        figure = plot_sc_violin(prepared, stats=stats, point_size=point_size,
                                plot_n_columns=plot_n_columns,
                                p_value_label_offset=p_value_label_offset, random_seed=random_seed,
                                color_values=color_values, facet_n_columns=facet_n_columns,
                title=title, axis_labels=axis_labels, legend_position=legend_position, figsize=figsize, show=show, save=save, dpi=dpi)
        figure.prepared = _make_plot_data(prepared, 'prepare_sc_violin')   # data behind the figure
        return figure

    @single_threaded
    def plot_spatial(self, *, coordinate_key=None, coordinate_columns=None, cell_type_column=None,
                           features=None, source=None, split_by=None, max_cell_count=200000,
                           random_seed=42, order=False, library_column=None, image_mapping=None,
                           facet_column=None, visium=None, y_direction=None, point_size=1,
                           point_alpha=0.8, color_values=None, expression_range=None,
                           expression_colors=None, plot_n_columns=None, title=None, image=None,
                           image_extent=None,
            axis_labels=True, legend_position=None, figsize=None, show=True, save=None, dpi=300):
        """Spatial plot of this object in one call: ``prepare_spatial`` then ``plot_spatial``;
        returns the figure.

        Parameters
        ----------
        coordinate_key : default None
            ``obsm`` key whose first two columns are x then y. Give at most one of
            ``coordinate_key`` or ``coordinate_columns``; with neither, ``obsm['spatial']`` is used
            (where the scTidy spatial readers store coordinates). With ``visium``, must hold
            full-resolution pixel coordinates (column, row).
        coordinate_columns : default None
            Two ``obs`` column names (x then y).
        cell_type_column : default None
            ``obs`` column for a categorical colour plot. Exactly one of ``cell_type_column`` or
            ``features`` is required.
        features : default None
            Feature name or list of names for continuous colour plots; one panel per feature.
        source : default None
            With ``features``: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'`` (read features as
            numeric ``obs`` columns); ``None`` picks the one source registered as natural-log1p
            normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none. Must be ``None`` for
            categorical plots.
        split_by : default None
            Optional ``obs`` column whose values define facets (missing values kept in a final "NA"
            facet); levels are categories, or sorted labels for strings.
        max_cell_count : default 200000
            Positive integer; when there are more observations, this many are sampled with the
            R-compatible RNG. ``None`` disables sampling.
        random_seed : default 42
            Integer in 0..2147483647 for the sampling RNG.
        order : default False
            Bool stored in the result; when ``True``, drawing stably sorts points by feature value.
            Rejected on the Visium path.
        library_column : default None
            ``obs`` column of library IDs; used together with ``image_mapping`` for multiple
            libraries/images.
        image_mapping : default None
            Mapping ``{image_id: {'library', 'coordinate_unit', 'y_direction' ('up'/'down'),
            optional 'image', 'image_extent'}}`` covering every observed library; coordinates are
            never transformed or combined.
        facet_column : default None
            Categorical ``obs`` column with nonmissing nonblank labels; sets ``split_by`` to this
            column (a given ``split_by`` must match) and orders facets by its levels.
        visium : default None
            Dict ``{'library_id': key of uns['spatial'], 'image_scale': 'lowres' or 'hires',
            'pt_size_factor': ...}`` selecting the native Seurat image path for one Visium library;
            ``order`` and ``image_mapping`` are rejected there.
        y_direction : default None
            ``'up'`` (as R) or ``'down'`` (reverses y); required on the coordinate fallback path;
            must be unset for Visium and image-mapped preparations.
        point_size : default 1
            Positive point size (drawn as ``point_size / 5``); must stay at default on the Visium
            path.
        point_alpha : default 0.8
            Point opacity in (0, 1]; must stay at default on the Visium path.
        color_values : default None
            Categorical colours: named (possibly partial) mapping or unnamed per-level list. The
            global default categorical palette (``'hue'`` unless changed with
            ``set_default_palette``) supplies defaults and fills gaps. Rejected for feature plots.
        expression_range : default None
            Two finite increasing numbers used as continuous colour limits (values squished).
            Feature plots only; on the native Visium image path rejected unless one plot is
            faceted.
        expression_colors : default None
            At least two colours for the continuous gradient instead of viridis. Feature plots
            only; on the native Visium image path rejected unless one plot is faceted.
        plot_n_columns : default None
            Positive integer number of columns when several plots are wrapped; default ``min(4,
            n)``.
        title : default None
            String title for a single plot; rejected with several features (each is titled by its
            feature).
        image : default None
            One caller-registered RGB/RGBA array drawn under every panel on the fallback path
            (Python extension).
        image_extent : default None
            ``(xmin, xmax, ymin, ymax)`` extent of ``image``.
        axis_labels : default True
            Set to False to hide axis titles, ticks and tick labels without changing limits.
        legend_position : default None
            Preserve panel defaults (continuous Visium features: top; categorical and fallback
            plots: right). An explicit right, left, top, bottom or none applies to visible legends;
            hidden guides stay hidden.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.

        Returns
        -------
        plotnine ``ggplot`` for a single plot, or a plotnine composition wrapping several plots,
        with the ``prepare_spatial`` result attached as ``.prepared``; the attribute is kept by
        ``+`` (e.g. ``fig + theme_bw()``).

        Examples
        --------
        >>> fig = obj.plot_spatial(coordinate_key='spatial', cell_type_column='seurat_leiden_igraph_res_0_5', y_direction='down')
        >>> fig = obj.plot_spatial(coordinate_key='spatial', cell_type_column='seurat_leiden_igraph_res_0_5', y_direction='down', show=False, save='figure.png')
        """
        from sctidy.core.plot_data import _make_plot_data
        from sctidy.spatial.spatial_plots import plot_spatial, prepare_spatial
        prepared = prepare_spatial(self, coordinate_key=coordinate_key,
                                   coordinate_columns=coordinate_columns,
                                   cell_type_column=cell_type_column, features=features,
                                   source=source, split_by=split_by, max_cell_count=max_cell_count,
                                   random_seed=random_seed, order=order,
                                   library_column=library_column, image_mapping=image_mapping,
                                   facet_column=facet_column, visium=visium)
        figure = plot_spatial(prepared, y_direction=y_direction, point_size=point_size,
                              point_alpha=point_alpha, color_values=color_values,
                              expression_range=expression_range, expression_colors=expression_colors,
                              plot_n_columns=plot_n_columns, title=title, image=image,
                              image_extent=image_extent,
                axis_labels=axis_labels, legend_position=legend_position, figsize=figsize, show=show, save=save, dpi=dpi)
        figure.prepared = _make_plot_data(prepared, 'prepare_spatial')   # data behind the figure
        return figure

    @single_threaded
    def plot_cell_type_percentage(self, groupby='sample_id', cell_type_column='celltype', *,
                                        group_order=None, cell_type_order=None, facet_column=None,
                                        color_values=None, show_value=True, show_line=True,
                                        bar_width=0.6, legend_position='right', title=None,
                                        y_axis_title_size=13, y_axis_text_size=11.7,
                                        x_axis_text_size=12, x_axis_text_angle=30, value_size=3,
            axis_labels=True, figsize=None, show=True, save=None, dpi=300):
        """Stacked cell-type percentage bars from this object's ``obs`` in one call:
        ``prepare_cell_type_percentage`` then ``plot_cell_type_percentage``; returns the figure.

        Parameters
        ----------
        groupby : default 'sample_id'
            Non-empty name of the grouping column (bars).
        cell_type_column : default 'celltype'
            Non-empty name of the cell-type column (stack categories).
        group_order : default None
            Optional non-empty unique string(s) moved to the front of the group levels (otherwise
            first-appearance order); unobserved names are ignored.
        cell_type_order : default None
            Same as ``group_order``, for cell-type levels.
        facet_column : default None
            Optional existing column of non-missing, non-blank labels used as facets; levels follow
            category order for categoricals, otherwise first appearance.
        color_values : default None
            ``None`` (the global default categorical palette over all cell types, ``'hue'`` unless
            changed with ``set_default_palette``), a dict overriding matching cell types (unmatched
            names warn; no match raises), or a sequence with at least one colour per cell type (the
            first ones are used). Colours must be valid matplotlib colours.
        show_value : default True
            Bool; draw percentage and count labels.
        show_line : default True
            Bool; draw boundary segments between adjacent bars (only when there is more than one
            group).
        bar_width : default 0.6
            Finite bar width in (0, 1].
        legend_position : default 'right'
            One of ``'right'``, ``'left'``, ``'top'``, ``'bottom'``, ``'none'``.
        title : default None
            Optional plot title string.
        y_axis_title_size : default 13
            Positive font size (points) of the y-axis title.
        y_axis_text_size : default 11.7
            Positive font size (points) of the y-axis percentage labels.
        x_axis_text_size : default 12
            Positive font size (points) of the x-axis group labels.
        x_axis_text_angle : default 30
            Finite rotation of the x-axis group labels in degrees (0: horizontal, centred).
        value_size : default 3
            Positive text size of the percentage and count labels on the bars (ggplot2 mm units, as
            ``geom_text(size=)``; 3 is about 8.5 pt).
        axis_labels : default True
            Set to False to hide axis titles, ticks and tick labels without changing limits.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.

        Returns
        -------
        plotnine ``ggplot``, with the ``prepare_cell_type_percentage`` result attached as
        ``.prepared``; the attribute is kept by ``+`` (e.g. ``fig + theme_bw()``).

        Examples
        --------
        >>> fig = obj.plot_cell_type_percentage('sample_id', 'seurat_leiden_igraph_res_0_5', show_value=False)
        >>> fig = obj.plot_cell_type_percentage('sample_id', 'seurat_leiden_igraph_res_0_5', show_value=False, show=False, save='figure.png')
        """
        from sctidy.core.plot_data import _make_plot_data
        from sctidy.stats.composition_plotting import plot_cell_type_percentage, prepare_cell_type_percentage
        prepared = prepare_cell_type_percentage(self._adata.obs, groupby=groupby,
                                                cell_type_column=cell_type_column,
                                                group_order=group_order,
                                                cell_type_order=cell_type_order,
                                                facet_column=facet_column)
        figure = plot_cell_type_percentage(prepared, color_values=color_values,
                                           show_value=show_value, show_line=show_line,
                                           bar_width=bar_width, legend_position=legend_position,
                                           title=title, y_axis_title_size=y_axis_title_size,
                                           y_axis_text_size=y_axis_text_size,
                                           x_axis_text_size=x_axis_text_size,
                                           x_axis_text_angle=x_axis_text_angle,
                                           value_size=value_size,
                axis_labels=axis_labels, figsize=figsize, show=show, save=save, dpi=dpi)
        figure.prepared = _make_plot_data(prepared, 'prepare_cell_type_percentage')   # data behind the figure
        return figure

    @single_threaded
    def transfer_cell_labels(self, source, *, columns, overwrite=True,
                           unmatched='keep', source_only='error',
                           missing_labels='error', inplace=False,
                           output_column=None, fallback_column=None) -> 'sctidy_object':
        """Delegate exact shared-barcode annotation transfer lazily.

        Parameters
        ----------
        source : required
            In-memory AnnData or ``sctidy_object`` providing the labels.
        columns : required
            Non-empty sequence of unique ``source.obs`` column names (not a single string;
            ``'obs_id'`` not allowed).
        overwrite : default True
            Bool; required to replace existing target columns of the same name.
        unmatched : default 'keep'
            Target cells without a source match: ``'keep'`` (retain existing values, NA in new
            columns) or ``'error'``.
        source_only : default 'error'
            Source cells absent from the target: ``'error'`` or ``'ignore'``.
        missing_labels : default 'error'
            NA or empty-string labels in shared source cells: ``'error'`` or ``'propagate'``.
        inplace : default False
            Bool; commit the new ``obs`` to ``data`` and return it (views rejected).
        output_column : default None
            With ``fallback_column``, write the single selected source column under this new name;
            unmatched cells take the fallback value.
        fallback_column : default None
            Existing target ``obs`` column whose values are kept for unmatched cells; must be given
            together with ``output_column``.

        Returns
        -------
        Object of ``data``'s type with the transferred ``obs`` columns.

        Examples
        --------
        >>> obj = obj.transfer_cell_labels(ref, columns=['celltype'], unmatched='keep', source_only='ignore')
        """
        from sctidy.annotation.label_transfer import transfer_cell_labels
        return transfer_cell_labels(self, source, columns=columns, overwrite=overwrite,
            unmatched=unmatched, source_only=source_only,
            missing_labels=missing_labels, inplace=inplace,
            output_column=output_column, fallback_column=fallback_column)

    @single_threaded
    def predict_cell_labels(self, reference, *, label_column, reference_source=None,
                          query_source=None, same_scale, scale_description, features=None,
                          n_components=30, n_neighbors=15, min_support=None,
                          min_score_margin=None, max_dense_bytes=268435456, random_seed=42):
        """Predict query labels from a reference without changing either object.

        Parameters
        ----------
        reference : required
            Reference AnnData or ``sctidy_object`` (in memory).
        label_column : required
            Reference ``obs`` column with at least two classes (non-blank strings or integers).
        reference_source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'``; real numeric ndarray/CSR/CSC storage. ``None``
            picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``); among
            several the object default (``set_default_source``) chooses, otherwise it raises, as it
            does when there is none. Resolved on the reference.
        query_source : default None
            Same choices as ``reference_source``. ``None`` picks the one source registered as
            natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none. Resolved on the query.
        same_scale : required
            Must be ``True``: caller's declaration that both sources are on the same scale.
        scale_description : required
            Non-blank text describing that scale, stored in provenance.
        features : default None
            Ordered feature IDs present in both sources; ``None`` uses all reference source
            features also in the query source.
        n_components : default 30
            Number of PCA components (at most ``min(n_reference - 1, n_features)``).
        n_neighbors : default 15
            Number of nearest reference cells that vote (at most the number of reference cells).
        min_support : default None
            Optional inclusive threshold in [0, 1] on the winning vote fraction.
        min_score_margin : default None
            Optional inclusive threshold in [0, 1] on the top-two vote-fraction difference.
        max_dense_bytes : default 268435456
            Preflight budget for dense working arrays; exceeding it raises before materialization.
        random_seed : default 42
            Integer in [0, 2**32 - 1] passed to scikit-learn ``PCA``.

        Returns
        -------
        ``DataFrame`` indexed by query ``obs_id`` with ``winning_label``, ``predicted_label``,
        ``vote_support``, ``vote_margin``, ``assigned``; provenance in
        ``attrs['sctidy_label_prediction']``.

        Examples
        --------
        >>> predictions = obj.predict_cell_labels(ref, label_column='celltype', reference_source='layer:lognorm', query_source='layer:lognorm', same_scale=True, scale_description='log1p of counts per 10,000')
        """
        from sctidy.annotation.label_prediction import predict_cell_labels
        return predict_cell_labels(reference, self, label_column=label_column,
            reference_source=reference_source, query_source=query_source,
            same_scale=same_scale, scale_description=scale_description, features=features,
            n_components=n_components, n_neighbors=n_neighbors, min_support=min_support,
            max_dense_bytes=max_dense_bytes, random_seed=random_seed,
            min_score_margin=min_score_margin)

    @single_threaded
    def find_transfer_anchors(self, reference, *, features=None, reference_source=None, query_source=None,
                            normalization_method='LogNormalize', reduction='pcaproject',
                            n_pcs=30, k_anchor=5, k_score=30, k_filter=None,
                            l2_norm=True, nn_method='exact', approx_pca=False,
                            sct_key='sct', max_dense_bytes=268435456):
        """Find native Seurat 5.4.0 exact-mode anchors with self as query.

        Parameters
        ----------
        reference : required
            Reference AnnData or ``sctidy_object`` (in memory).
        features : default None
            Ordered unique feature IDs present in both sources; ``None`` uses reference
            ``var['highly_variable']`` (bool, no NA) intersected with both sources.
        reference_source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` with non-negative LogNormalize values; required
            for LogNormalize. Must be ``None`` for SCT (the reference comes from its SCT record).
        query_source : default None
            Same choices as ``reference_source``, in the same units; for SCT, the query's raw UMI
            counts (library size = total over all genes of this source). For LogNormalize, ``None``
            picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``); among
            several the object default (``set_default_source``) chooses, otherwise it raises, as it
            does when there is none. For SCT, ``None`` picks the registered raw counts
            (``'layer:counts'``, else ``X``).
        normalization_method : default 'LogNormalize'
            ``'LogNormalize'`` or ``'SCT'`` (``reduction='pcaproject'`` only; see above). It also
            fixes the input scale: LogNormalize data in both sources, or raw UMI counts in
            ``query_source`` for SCT.
        reduction : default 'pcaproject'
            ``'pcaproject'``, ``'rpca'`` or ``'cca'``; ``'jpca'`` is rejected as in Seurat 6.0.1.
        n_pcs : default 30
            Number of components; dims ``1..n_pcs`` are all used. Upper limit depends on cells,
            features and ``reduction``.
        k_anchor : default 5
            Neighbours used to find reciprocal anchors.
        k_score : default 30
            Neighbours used for anchor scoring.
        k_filter : default None
            Neighbours for anchor filtering in unscaled expression space; ``None`` disables
            filtering (Seurat ``k.filter=NA``).
        l2_norm : default True
            Bool; L2-normalise embeddings before the anchor search.
        nn_method : default 'exact'
            Only ``'exact'`` is implemented (no Annoy).
        approx_pca : default False
            Only ``False`` is implemented (full SVD).
        sct_key : default 'sct'
            ``key_added`` of the reference ``run_sctransform`` result (used only with SCT).
        max_dense_bytes : default 268435456
            Preflight budget for estimated dense working arrays; exceeding it raises before
            materialization (not an RSS guarantee).

        Returns
        -------
        ``dict`` with ``'anchors'`` (DataFrame ``reference_cell``, ``query_cell``, ``score``,
        ``shared_neighbors``), ``'reference_embedding'``, ``'query_embedding'``, ``'loadings'``,
        ``'weight_embeddings'`` (query embeddings available for weighting),
        ``'feature_statistics'``, ``'reciprocal'`` (only for ``rpca``) and ``'provenance'``.

        Examples
        --------
        >>> anchors = obj.find_transfer_anchors(ref, reference_source='layer:lognorm', query_source='layer:lognorm', reduction='pcaproject', n_pcs=30)
        """
        from sctidy.annotation.anchor_transfer import find_transfer_anchors
        return find_transfer_anchors(reference, self, features=features,
            reference_source=reference_source, query_source=query_source,
            normalization_method=normalization_method, reduction=reduction,
            n_pcs=n_pcs, k_anchor=k_anchor, k_score=k_score,
            k_filter=k_filter, l2_norm=l2_norm, nn_method=nn_method, approx_pca=approx_pca,
            sct_key=sct_key, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def apply_cell_label_prediction(self, predictions, *, prefix='label_prediction_',
                                 overwrite=False, inplace=False) -> 'sctidy_object':
        """Apply a separately reviewed prediction table to this object.

        Parameters
        ----------
        predictions : required
            Unmodified result of ``predict_cell_labels`` (including its ``attrs`` provenance).
        prefix : default 'label_prediction_'
            Non-blank prefix for the written columns.
        overwrite : default False
            Bool; required to replace existing destination columns.
        inplace : default False
            Bool; commit the new ``obs`` to ``data`` and return it (views rejected).

        Returns
        -------
        Object of ``data``'s type with the prefixed prediction columns.

        Examples
        --------
        >>> obj = obj.apply_cell_label_prediction(predictions)
        """
        from sctidy.annotation.label_prediction import apply_cell_label_prediction
        return apply_cell_label_prediction(self, predictions, prefix=prefix,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def split_by_sample(self, *, sample_column=None, missing='error', keep_metadata_columns=None):
        """Return a Python list of independent sample wrappers.

        Parameters
        ----------
        sample_column : default None
            Existing ``obs`` column of sample labels (nonblank strings or finite non-bool numbers;
            numeric types are kept distinct). ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; it raises when there is none or several.
        missing : default 'error'
            Missing-label policy; only ``'error'`` is supported.
        keep_metadata_columns : default None
            Optional sequence of ``obs`` columns to keep in each child (plus ``sample_column``;
            must include the active identity column if set). ``None`` keeps all columns.

        Returns
        -------
        list of AnnData or ``sctidy_object`` children (same type as input), one per sample.

        Examples
        --------
        >>> children = obj.split_by_sample(sample_column='sample')
        """
        from sctidy.qc.sample_split import split_by_sample
        return split_by_sample(self, sample_column=sample_column, missing=missing,
                               keep_metadata_columns=keep_metadata_columns)

    @single_threaded
    def split_by_ident(self, *, source=None, identity_column='sample_id', species=None,
                     keep_metadata_columns=None, preserve_existing_mitochondrial=False,
                     run_qc=False, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), n_mads=4,
                     directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'),
                     return_qc_report=False, min_diff='auto'):
        """Return a dict of R split_seurat_by_ident-style sample wrappers.

        ``obs`` must hold the Seurat columns ``orig_ident``, ``nCount_RNA`` and ``nFeature_RNA``
        (an object read from a Seurat file has them; a merge from ``run_samples_integration`` does
        not).

        Parameters
        ----------
        source : default None
            Count source for the QC percentages: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None``
            picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
        identity_column : default 'sample_id'
            Existing ``obs`` column whose labels (R ``as.character``) define the split.
        species : default None
            ``'human'`` (``^MT-``, ``^HB[^P]``, ``^RP[SL]``) or ``'mouse'`` (``^mt-``, ``^Hb[^p]``,
            ``^Rp[sl]``); ``None`` uses the species recorded on the object (or its Ensembl gene
            IDs) and raises when it is unknown.
        keep_metadata_columns : default None
            Optional sequence of extra ``obs`` columns kept after the crop (e.g. ``sample``,
            ``pct_hb``, ``pct_rb``); must include the active identity column if set.
        preserve_existing_mitochondrial : default False
            Bool; ``True`` keeps an existing ``pct_mt`` column instead of recomputing it.
        run_qc : default False
            Bool; ``True`` applies ``sc_qc_filter.filter_qc`` MAD filtering to each sample before
            the crop; a sample left empty raises.
        qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
            Nonempty unique sequence of ``obs`` metrics filtered when ``run_qc=True``; default
            ``('nFeature_RNA', 'nCount_RNA', 'pct_mt')``.
        n_mads : default 4
            Number of MADs for the QC bounds (used when ``run_qc=True``).
        directions : default ('both', 'both', 'higher')
            Per-metric outlier direction (``'both'``, ``'lower'`` or ``'higher'``), length 1
            (recycled) or ``len(qc_columns)``.
        log_columns : default ('nFeature_RNA', 'nCount_RNA')
            Metrics transformed with log10(x + 1) before MAD bounds.
        return_qc_report : default False
            Bool; ``True`` returns both objects and per-sample QC reports.
        min_diff : default 'auto'
            Used when ``run_qc=True``. Minimum distance of a MAD bound from the batch median, on
            the evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'`` sets 1 percentage
            point for ``pct_mt`` when it is selected: in single-nucleus data most nuclei have
            ``pct_mt`` near 0, so the plain MAD upper bound collapses to about 0 and removes many
            nuclei. ``None`` keeps the plain MAD bounds (scuttle default); a dict ``{metric:
            value}`` (finite, >= 0) sets it per selected metric. Widened bounds are marked
            ``min_diff_applied`` in the audit thresholds and reported in one warning.

        Returns
        -------
        dict ``{sample_label: child}``; with ``return_qc_report=True``, dict with ``objects`` (that
        dict) and ``qc_reports`` (per-sample reports, or ``None`` without ``run_qc``).

        Examples
        --------
        >>> per_sample = obj.split_by_ident(source='layer:counts', identity_column='sample', species='human')
        """
        from sctidy.qc.sample_split import split_by_ident
        return split_by_ident(self, source=source, identity_column=identity_column, species=species,
                              keep_metadata_columns=keep_metadata_columns,
                              preserve_existing_mitochondrial=preserve_existing_mitochondrial,
                              run_qc=run_qc, qc_columns=qc_columns, n_mads=n_mads, directions=directions,
                              log_columns=log_columns, return_qc_report=return_qc_report,
                              min_diff=min_diff)

    @single_threaded
    def rename_cells_to_barcode(self) -> 'sctidy_object':
        """Return a copy whose cell names are their terminal barcodes.

        Returns
        -------
        renamed copy of the input (same type).

        Examples
        --------
        >>> obj = obj.rename_cells_to_barcode()
        """
        from sctidy.qc.sample_split import rename_cells_to_barcode
        return rename_cells_to_barcode(self)

    @single_threaded
    def remove_cell_prefix(self, *, prefix=None, identity_column='sample_id') -> 'sctidy_object':
        """Return a copy with sample prefixes removed from cell names.

        Parameters
        ----------
        prefix : default None
            Prefix removed from every cell as ``^<prefix>_*``. ``None`` removes, per cell, its own
            ``identity_column`` label followed by one or more underscores (``^<label>_+``).
        identity_column : default 'sample_id'
            Existing ``obs`` column whose labels are used when ``prefix=None`` (must name an
            existing column in either case).

        Returns
        -------
        renamed copy of the input (same type).

        Examples
        --------
        >>> obj = obj.remove_cell_prefix(identity_column='sample')
        """
        from sctidy.qc.sample_split import remove_cell_prefix
        return remove_cell_prefix(self, prefix=prefix, identity_column=identity_column)

    @single_threaded
    def find_subclusters(self, *, groupby=None, groups, resolutions, route=None, cluster_method=None,
                         leiden_method=None, graph_key=None, cluster_prefix='subcluster',
                         random_seed=0, overwrite=False, default_resolution=None,
                         inplace=False) -> 'sctidy_object':
        """Subcluster selected groups on the existing graph; labels cover all cells.

        Parameters
        ----------
        groupby : default None
            Existing obs column holding group labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        groups : required
            Nonempty sequence of unique labels that all occur in ``groupby``.
        resolutions : required
            Positive number or nonempty sequence of unique positive numbers.
        route : default None
            ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        cluster_method : default None
            Algorithm of the route, as in ``find_clusters``; ``None`` follows the workflow.
        leiden_method : default None
            ``route='seurat'``, ``cluster_method='leiden'`` only; ``None`` follows the workflow.
        graph_key : default None
            ``obsp`` SNN graph (``'seurat'``) or neighbours key (``'scanpy'``); ``None`` uses
            ``'snn'`` or ``'neighbors'``.
        cluster_prefix : default 'subcluster'
            Prefix of the label columns.
        random_seed : default 0
            Integer seed shared by all resolutions.
        overwrite : default False
            Allow replacing existing columns with the same name.
        default_resolution : default None
            Active identity to set on the returned object: ``None`` leaves it unchanged, a positive
            number selects the resolution column matching that resolution (within 1e-10), and
            ``'stability'`` selects the stability-centre column (highest median pairwise adjusted
            Rand index among the resolution columns; ties go to the later column; needs at least
            three resolution columns and at least two clusters). Recorded in
            ``uns['sctidy']['subcluster']['resolution_selection']``.
        inplace : default False
            Modify this object instead of returning a new one.

        Returns
        -------
        sctidy_object with all cells and the subcluster label columns.

        Examples
        --------
        >>> obj = obj.find_subclusters(groupby='seurat_leiden_igraph_res_0_5', groups=['3'], resolutions=[0.3, 0.5])
        """
        from sctidy.clustering.subcluster import find_subclusters
        return find_subclusters(self, groupby=groupby, groups=groups, resolutions=resolutions,
                                route=route, cluster_method=cluster_method,
                                leiden_method=leiden_method, graph_key=graph_key,
                                cluster_prefix=cluster_prefix, random_seed=random_seed,
                                overwrite=overwrite, default_resolution=default_resolution,
                                inplace=inplace)

    @single_threaded
    def annotate_subclusters_by_similarity(
            self, *, groupby=None, groups, reference, support=None,
            resolutions=None, source=None, route=None, batch_column=None, n_top_genes=2000,
            exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None,
            g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0, dims=30,
            resolution_start=0.1, resolution_end=0.9, resolution_step=0.1,
            cluster_method=None, leiden_method=None, cluster_prefix=None,
            default_resolution='stability', umap_min_dist=None, n_neighbors=None, spread=None,
            random_seed=42, max_dense_bytes=20_000_000_000,
            sample_column=None, reference_source=None,
            reference_cell_type_column='cell_type', reference_dataset_column='dataset',
            reference_n_cells_column='n_cells', min_reference_cells=20, min_query_cells=20,
            exclude_technical_genes=True, n_top_matches=5,
            dataset_column=None, lodo_column='lodo_confidence', tier_column='support_tier',
            compartment_column='compartment', strong_margin=0.02, moderate_margin=0.01,
            min_datasets=5, min_agree=0.5,
            state_column=None, subcluster_column=None, score_column=None,
            inplace=False) -> 'sctidy_object':
        """Annotate subclusters of the selected groups against a reference state table.

        Reclusters the selected cells with ``rerun_subclustering``, annotates every resolution
        with ``estimate_reference_similarity`` and ``annotate_by_similarity`` and writes the
        default resolution result back to the full object as obs columns and a
        ``uns['sctidy']['subcluster_annotation']`` record. See
        ``sctidy.workflows.subcluster_annotation.annotate_subclusters_by_similarity`` for
        parameters and return value.

        Parameters
        ----------
        groupby : default None
            Existing obs column holding group labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``) and raises when none is recorded.
        groups : required
            Nonempty sequence of unique labels of the target cell type(s); several groups are
            clustered together as in ``rerun_subclustering``.
        reference : required
            Reference pseudobulk unit AnnData, as in ``estimate_reference_similarity`` (raw counts
            in ``X`` or ``reference_source``; obs ``reference_cell_type_column``,
            ``reference_dataset_column`` and ``reference_n_cells_column``), or a reference bundle
            returned by ``read_reference`` (a standard reference resolves ``reference_source=None``
            to ``X``).
        support : default None
            Reference support table, as in ``annotate_by_similarity``; ``None`` uses the
            ``'support'`` entry of a reference bundle and raises ``ValueError`` for a plain
            reference object.
        resolutions : default None
            Optional explicit sequence of unique positive resolutions; ``None`` builds the grid
            from ``resolution_start``, ``resolution_end`` and ``resolution_step``.
        source : default None
            Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``); ``None`` uses the
            source of the parent's ``run_samples_integration`` record, else the registered
            raw-counts source.
        route : default None
            ``'seurat'`` or ``'scanpy'`` for integration and clustering; ``None`` follows the
            workflow.
        batch_column : default None
            Obs column of batch labels for the HVG consensus and Harmony; ``None`` uses the
            parent's ``run_samples_integration`` batch column, else ``'sample_id'``.
        n_top_genes : default 2000
            Integer >= 2; variable features for the reintegration and the similarity gene set.
        exclude_genes : default None
            As in ``run_samples_integration``.
        exclude_sex_genes : default False
            As in ``run_samples_integration``.
        run_cell_cycle : default False
            As in ``run_samples_integration``.
        s_genes : default None
            As in ``run_samples_integration``.
        g2m_genes : default None
            As in ``run_samples_integration``.
        vars_to_regress : default None
            As in ``run_samples_integration``.
        harmony_lambda : default 1.0
            Positive Harmony ridge penalty, or ``None`` for R harmony's automatic lambda.
        dims : default 30
            Leading ``X_pca_harmony`` dimensions for the graph and UMAP.
        resolution_start : default 0.1
            First resolution of the grid.
        resolution_end : default 0.9
            Last resolution of the grid.
        resolution_step : default 0.1
            Grid step.
        cluster_method : default None
            As in ``run_samples_clustering``.
        leiden_method : default None
            As in ``run_samples_clustering``.
        cluster_prefix : default None
            Optional prefix prepended to the subcluster label columns.
        default_resolution : default 'stability'
            Resolution whose labels are annotated and written back: ``'stability'`` selects the
            stability-centre column (highest median pairwise adjusted Rand index among the
            resolution columns), a positive number selects the matching resolution and ``None``
            keeps the last resolution.
        umap_min_dist : default None
            As in ``run_samples_clustering``.
        n_neighbors : default None
            As in ``run_samples_clustering`` (Scanpy route only).
        spread : default None
            As in ``run_samples_clustering`` (Scanpy route only).
        random_seed : default 42
            Integer in [0, 2**31-1] for PCA, Harmony, graph, clustering and UMAP.
        max_dense_bytes : default 20_000_000_000
            Positive byte limit forwarded to ``scale_data``.
        sample_column : default None
            Obs column of samples for the similarity; ``None`` uses the resolved ``batch_column``.
        reference_source : default None
            Count source of the reference, as in ``estimate_reference_similarity``.
        reference_cell_type_column : default 'cell_type'
            Reference obs column of states.
        reference_dataset_column : default 'dataset'
            Reference obs column of datasets.
        reference_n_cells_column : default 'n_cells'
            Reference obs column of cell counts.
        min_reference_cells : default 20
            Minimum cells per reference unit.
        min_query_cells : default 20
            Minimum cells per query subcluster.
        exclude_technical_genes : default True
            Bool; drop technical genes from the similarity gene set.
        n_top_matches : default 5
            Number of top matches kept in the similarity result.
        dataset_column : default None
            Support table column of dataset counts, as in ``annotate_by_similarity``.
        lodo_column : default 'lodo_confidence'
            Support table column of leave-one-dataset-out confidence.
        tier_column : default 'support_tier'
            Support table column of support tier.
        compartment_column : default 'compartment'
            Support table column of compartment.
        strong_margin : default 0.02
            Margin at or above which a call is ``'strong'``.
        moderate_margin : default 0.01
            Margin at or above which a call is ``'moderate'``.
        min_datasets : default 5
            Minimum supporting datasets.
        min_agree : default 0.5
            Minimum sample agreement fraction.
        state_column : default None
            Output obs column of the state call; ``None`` derives ``<target>_state``. Must be a
            nonempty name absent from ``obs``.
        subcluster_column : default None
            Output obs column of the subcluster label; ``None`` derives
            ``<target>_state_subcluster``. Must be a nonempty name absent from ``obs`` and distinct
            from the other two columns.
        score_column : default None
            Output obs column of the per-cell score; ``None`` derives ``<target>_state_score``.
            Must be a nonempty name absent from ``obs`` and distinct from the other two columns.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        sctidy_object with all cells and the subcluster annotation columns.

        Examples
        --------
        >>> obj = obj.annotate_subclusters_by_similarity(groupby='celltype', groups=['T cell'], reference=ref, support=support, source='layer:counts', reference_source='X')
        """
        from sctidy.workflows.subcluster_annotation import annotate_subclusters_by_similarity
        return annotate_subclusters_by_similarity(
            self, groupby=groupby, groups=groups, reference=reference, support=support,
            resolutions=resolutions, source=source, route=route, batch_column=batch_column,
            n_top_genes=n_top_genes, exclude_genes=exclude_genes,
            exclude_sex_genes=exclude_sex_genes, run_cell_cycle=run_cell_cycle,
            s_genes=s_genes, g2m_genes=g2m_genes, vars_to_regress=vars_to_regress,
            harmony_lambda=harmony_lambda, dims=dims, resolution_start=resolution_start,
            resolution_end=resolution_end, resolution_step=resolution_step,
            cluster_method=cluster_method, leiden_method=leiden_method,
            cluster_prefix=cluster_prefix, default_resolution=default_resolution,
            umap_min_dist=umap_min_dist, n_neighbors=n_neighbors, spread=spread,
            random_seed=random_seed, max_dense_bytes=max_dense_bytes,
            sample_column=sample_column, reference_source=reference_source,
            reference_cell_type_column=reference_cell_type_column,
            reference_dataset_column=reference_dataset_column,
            reference_n_cells_column=reference_n_cells_column,
            min_reference_cells=min_reference_cells, min_query_cells=min_query_cells,
            exclude_technical_genes=exclude_technical_genes, n_top_matches=n_top_matches,
            dataset_column=dataset_column, lodo_column=lodo_column, tier_column=tier_column,
            compartment_column=compartment_column, strong_margin=strong_margin,
            moderate_margin=moderate_margin, min_datasets=min_datasets, min_agree=min_agree,
            state_column=state_column, subcluster_column=subcluster_column,
            score_column=score_column, inplace=inplace)

    def annotate_celltype_subclusters(
            self, *, groupby=None, celltypes=None, invert=False, reference, support=None,
            resolutions=None, source=None, route=None, batch_column=None, n_top_genes=2000,
            exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None,
            g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0, dims=30,
            resolution_start=0.1, resolution_end=0.9, resolution_step=0.1,
            cluster_method=None, leiden_method=None, cluster_prefix=None,
            default_resolution='stability', umap_min_dist=None, n_neighbors=None, spread=None,
            random_seed=42, max_dense_bytes=20_000_000_000,
            sample_column=None, reference_source=None,
            reference_cell_type_column='cell_type', reference_dataset_column='dataset',
            reference_n_cells_column='n_cells', min_reference_cells=20, min_query_cells=20,
            exclude_technical_genes=True, n_top_matches=5,
            dataset_column=None, lodo_column='lodo_confidence', tier_column='support_tier',
            compartment_column='compartment', strong_margin=0.02, moderate_margin=0.01,
            min_datasets=5, min_agree=0.5) -> dict:
        """Annotate subclusters of several cell types against a reference state table.

        Runs ``annotate_subclusters_by_similarity`` once per selected cell type and returns one
        ``sctidy_object`` per cell type in a ``sctidy_dict``. See
        ``sctidy.workflows.subcluster_annotation.annotate_celltype_subclusters`` for parameters
        and return value.

        Parameters
        ----------
        groupby : default None
            Existing obs column holding cell type labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``) and raises when none is recorded.
        celltypes : default None
            Optional nonempty sequence of unique strings; labels of ``obs[groupby]`` to annotate,
            in this order. ``None`` keeps every label of ``obs[groupby]`` in order of appearance.
        invert : default False
            Bool; ``True`` keeps the complement of ``celltypes`` in ``obs[groupby]`` appearance
            order. Requires ``celltypes``; an empty complement raises ``ValueError``.
        reference : required
            Reference pseudobulk unit AnnData, as in ``estimate_reference_similarity``, or a
            reference bundle returned by ``read_reference`` (a standard reference resolves
            ``reference_source=None`` to ``X``).
        support : default None
            Reference support table, as in ``annotate_by_similarity``; ``None`` uses the
            ``'support'`` entry of a reference bundle and raises ``ValueError`` for a plain
            reference object.
        resolutions : default None
            Optional explicit sequence of unique positive resolutions; ``None`` builds the grid
            from ``resolution_start``, ``resolution_end`` and ``resolution_step``.
        source : default None
            Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``).
        route : default None
            ``'seurat'`` or ``'scanpy'`` for integration and clustering; ``None`` follows the
            workflow.
        batch_column : default None
            Obs column of batch labels for the HVG consensus and Harmony.
        n_top_genes : default 2000
            Integer >= 2; variable features for the reintegration and the similarity gene set.
        exclude_genes : default None
            As in ``run_samples_integration``.
        exclude_sex_genes : default False
            As in ``run_samples_integration``.
        run_cell_cycle : default False
            As in ``run_samples_integration``.
        s_genes : default None
            As in ``run_samples_integration``.
        g2m_genes : default None
            As in ``run_samples_integration``.
        vars_to_regress : default None
            As in ``run_samples_integration``.
        harmony_lambda : default 1.0
            Positive Harmony ridge penalty, or ``None`` for R harmony's automatic lambda.
        dims : default 30
            Leading ``X_pca_harmony`` dimensions for the graph and UMAP.
        resolution_start : default 0.1
            First resolution of the grid.
        resolution_end : default 0.9
            Last resolution of the grid.
        resolution_step : default 0.1
            Grid step.
        cluster_method : default None
            As in ``run_samples_clustering``.
        leiden_method : default None
            As in ``run_samples_clustering``.
        cluster_prefix : default None
            Optional prefix prepended to the subcluster label columns.
        default_resolution : default 'stability'
            Resolution whose labels are annotated and written back (see
            ``annotate_subclusters_by_similarity``).
        umap_min_dist : default None
            As in ``run_samples_clustering``.
        n_neighbors : default None
            As in ``run_samples_clustering`` (Scanpy route only).
        spread : default None
            As in ``run_samples_clustering`` (Scanpy route only).
        random_seed : default 42
            Integer in [0, 2**31-1] for PCA, Harmony, graph, clustering and UMAP.
        max_dense_bytes : default 20_000_000_000
            Positive byte limit forwarded to ``scale_data``.
        sample_column : default None
            Obs column of samples for the similarity and the ``sample_id`` column of
            ``cell_states``; ``None`` uses the resolved ``batch_column``.
        reference_source : default None
            Count source of the reference, as in ``estimate_reference_similarity``.
        reference_cell_type_column : default 'cell_type'
            Reference obs column of states.
        reference_dataset_column : default 'dataset'
            Reference obs column of datasets.
        reference_n_cells_column : default 'n_cells'
            Reference obs column of cell counts.
        min_reference_cells : default 20
            Minimum cells per reference unit.
        min_query_cells : default 20
            Minimum cells per query subcluster.
        exclude_technical_genes : default True
            Bool; drop technical genes from the similarity gene set.
        n_top_matches : default 5
            Number of top matches kept in the similarity result.
        dataset_column : default None
            Support table column of dataset counts, as in ``annotate_by_similarity``.
        lodo_column : default 'lodo_confidence'
            Support table column of leave-one-dataset-out confidence.
        tier_column : default 'support_tier'
            Support table column of support tier.
        compartment_column : default 'compartment'
            Support table column of compartment.
        strong_margin : default 0.02
            Margin at or above which a call is ``'strong'``.
        moderate_margin : default 0.01
            Margin at or above which a call is ``'moderate'``.
        min_datasets : default 5
            Minimum supporting datasets.
        min_agree : default 0.5
            Minimum sample agreement fraction.

        Returns
        -------
        ``sctidy_dict`` keyed by the selected cell type strings, in selection order, each value a
        ``sctidy_object`` with the cells of that cell type only, the original obs columns plus
        ``<ct>_state``, ``<ct>_state_subcluster`` and ``<ct>_state_score``, and
        ``uns['sctidy']['subcluster_annotation']``, followed by the aggregate DataFrame keys
        ``summary``, ``annotations``, ``resolution_summary``, ``resolution_ari`` and
        ``cell_states``, as in the module function.

        Examples
        --------
        >>> res = obj.annotate_celltype_subclusters(groupby='celltype', celltypes=['T cell', 'B cell'], reference=ref, support=support, source='layer:counts', reference_source='X')
        """
        from sctidy.workflows.subcluster_annotation import annotate_celltype_subclusters
        return annotate_celltype_subclusters(
            self, groupby=groupby, celltypes=celltypes, invert=invert, reference=reference,
            support=support,
            resolutions=resolutions, source=source, route=route, batch_column=batch_column,
            n_top_genes=n_top_genes, exclude_genes=exclude_genes,
            exclude_sex_genes=exclude_sex_genes, run_cell_cycle=run_cell_cycle,
            s_genes=s_genes, g2m_genes=g2m_genes, vars_to_regress=vars_to_regress,
            harmony_lambda=harmony_lambda, dims=dims, resolution_start=resolution_start,
            resolution_end=resolution_end, resolution_step=resolution_step,
            cluster_method=cluster_method, leiden_method=leiden_method,
            cluster_prefix=cluster_prefix, default_resolution=default_resolution,
            umap_min_dist=umap_min_dist, n_neighbors=n_neighbors, spread=spread,
            random_seed=random_seed, max_dense_bytes=max_dense_bytes,
            sample_column=sample_column, reference_source=reference_source,
            reference_cell_type_column=reference_cell_type_column,
            reference_dataset_column=reference_dataset_column,
            reference_n_cells_column=reference_n_cells_column,
            min_reference_cells=min_reference_cells, min_query_cells=min_query_cells,
            exclude_technical_genes=exclude_technical_genes, n_top_matches=n_top_matches,
            dataset_column=dataset_column, lodo_column=lodo_column, tier_column=tier_column,
            compartment_column=compartment_column, strong_margin=strong_margin,
            moderate_margin=moderate_margin, min_datasets=min_datasets,
            min_agree=min_agree)

    @single_threaded
    def rerun_subclustering(self, *, groupby=None, groups, resolutions=None, source=None, route=None,
                            batch_column=None, n_top_genes=2000, exclude_genes=None,
                            exclude_sex_genes=False, run_cell_cycle=False, s_genes=None,
                            g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0, dims=30,
                            resolution_start=0.1, resolution_end=0.9, resolution_step=0.1,
                            cluster_method=None, leiden_method=None, cluster_prefix=None,
                            default_resolution=None, umap_min_dist=None, n_neighbors=None,
                            spread=None, random_seed=42,
                            max_dense_bytes=20_000_000_000) -> 'sctidy_object':
        """Reintegrate, reduce and recluster the selected groups; returns them as a new object.

        Parameters
        ----------
        groupby : default None
            Existing obs column holding group labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        groups : required
            Nonempty sequence of unique labels that all occur in ``groupby``; at least four cells
            must be selected.
        resolutions : default None
            Optional explicit sequence of unique positive resolutions; ``None`` builds the grid
            from ``resolution_start``, ``resolution_end`` and ``resolution_step``.
        source : default None
            Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``); ``None`` uses the
            source the parent was integrated from (``run_samples_integration`` record), else the
            registered raw-counts source.
        route : default None
            ``'seurat'`` or ``'scanpy'`` for integration and clustering; ``None`` follows the
            workflow: ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        batch_column : default None
            Obs column of batch labels for the HVG consensus and Harmony; ``None`` uses the
            parent's ``run_samples_integration`` batch column, else ``'sample_id'``.
        n_top_genes : default 2000
            Integer >= 2; number of variable features (capped at ``n_vars``).
        exclude_genes : default None
            As in ``run_samples_integration``.
        exclude_sex_genes : default False
            As in ``run_samples_integration``.
        run_cell_cycle : default False
            As in ``run_samples_integration`` (Seurat route only).
        s_genes : default None
            As in ``run_samples_integration``.
        g2m_genes : default None
            As in ``run_samples_integration``.
        vars_to_regress : default None
            As in ``run_samples_integration``: ``None`` regresses ``pct_mt`` on the Seurat route
            and nothing on the Scanpy route.
        harmony_lambda : default 1.0
            Positive Harmony ridge penalty, or ``None`` for R harmony's automatic lambda.
        dims : default 30
            Leading ``X_pca_harmony`` dimensions for the graph and UMAP (Seurat ``dims = 1:dims``;
            capped at the number of PCs with a warning).
        resolution_start : default 0.1
            First resolution of the grid.
        resolution_end : default 0.9
            Last resolution of the grid.
        resolution_step : default 0.1
            Grid step.
        cluster_method : default None
            As in ``run_samples_clustering``; ``None`` uses the workflow's choice.
        leiden_method : default None
            As in ``run_samples_clustering``.
        cluster_prefix : default None
            Optional prefix prepended to the label columns.
        default_resolution : default None
            Active identity to set: ``None`` keeps the last resolution, a positive number selects
            the resolution column matching that resolution (within 1e-10) and ``'stability'``
            selects the stability-centre column (highest median pairwise adjusted Rand index among
            the resolution columns; ties go to the later column; needs at least three resolutions
            and at least two clusters). The choice is recorded in
            ``uns['sctidy']['subcluster']['resolution_selection']`` and in the
            ``run_samples_clustering`` record.
        umap_min_dist : default None
            As in ``run_samples_clustering``.
        n_neighbors : default None
            As in ``run_samples_clustering`` (Scanpy route only).
        spread : default None
            As in ``run_samples_clustering`` (Scanpy route only).
        random_seed : default 42
            Integer in [0, 2**31-1] for PCA, Harmony, graph, clustering and UMAP.
        max_dense_bytes : default 20_000_000_000
            Positive byte limit forwarded to ``scale_data``.

        Returns
        -------
        sctidy_object with the selected cells only.

        Examples
        --------
        >>> sub = obj.rerun_subclustering(groupby='celltype', groups=['T cell'], resolutions=[0.3, 0.5])
        """
        from sctidy.workflows.samples_workflow import rerun_subclustering
        return rerun_subclustering(
            self, groupby=groupby, groups=groups, resolutions=resolutions, source=source,
            route=route, batch_column=batch_column, n_top_genes=n_top_genes,
            exclude_genes=exclude_genes,
            exclude_sex_genes=exclude_sex_genes, run_cell_cycle=run_cell_cycle, s_genes=s_genes,
            g2m_genes=g2m_genes, vars_to_regress=vars_to_regress,
            harmony_lambda=harmony_lambda, dims=dims, resolution_start=resolution_start,
            resolution_end=resolution_end, resolution_step=resolution_step,
            cluster_method=cluster_method, leiden_method=leiden_method,
            cluster_prefix=cluster_prefix, default_resolution=default_resolution,
            umap_min_dist=umap_min_dist, n_neighbors=n_neighbors, spread=spread,
            random_seed=random_seed, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def run_harmony(self, *, batch_column, reduction='pca', key_added='X_pca_harmony',
                   random_seed=0, theta=None, lamb=None, sigma=0.1, n_clusters=None,
                   max_iter_harmony=10, max_iter_kmeans=20, epsilon_harmony=None,
                   epsilon_cluster=1e-5, backend='harmonypy', overwrite=False, inplace=False) -> 'sctidy_object':
        """Delegate explicit embedding integration; see sc_integration.run_harmony.

        Parameters
        ----------
        batch_column : required
            Existing obs column with at least two batches of finite numbers or nonempty strings (no
            missing, bool or mixed values).
        reduction : default 'pca'
            Lowercase reduction name of the input embedding (e.g. ``'pca'`` reads
            ``obsm['X_pca']``).
        key_added : default 'X_pca_harmony'
            Exact output obsm key (no ``X_`` prefix added); nonblank, no whitespace or slash; must
            not be the source or another protected representation.
        random_seed : default 0
            Integer seed in [0, 2**32-1] (``harmonypy``) or [0, 2**31-1] (``harmony_r``).
        theta : default None
            Scalar diversity penalty (0 or positive); ``None`` keeps the backend default.
        lamb : default None
            Scalar positive ridge penalty; ``None`` keeps the backend default (1 in harmonypy;
            automatic lambda in ``harmony_r``).
        sigma : default 0.1
            Positive soft-clustering width.
        n_clusters : default None
            Number of clusters in [2, n_obs]; ``None`` uses ``min(round(n_obs/30), 100)`` and
            raises if that is below 2.
        max_iter_harmony : default 10
            Positive integer maximum Harmony iterations.
        max_iter_kmeans : default 20
            Positive integer maximum clustering iterations per round.
        epsilon_harmony : default None
            Positive Harmony convergence tolerance; ``None`` gives 1e-4 (``harmonypy``) or 1e-2
            (``harmony_r``).
        epsilon_cluster : default 1e-05
            Positive clustering convergence tolerance.
        backend : default 'harmonypy'
            ``'harmonypy'`` or ``'harmony_r'``.
        overwrite : default False
            Allow replacing an existing ``obsm[key_added]``.
        inplace : default False
            Modify and return ``data`` instead of an independent copy.

        Returns
        -------
        Object of the input type with the corrected embedding in ``obsm[key_added]`` and the
        configuration (including convergence status) in
        ``uns['sctidy']['integration']['run_harmony']``; the corrected embedding becomes the
        default reduction (``uns['sctidy']['defaults']['reduction']``).

        Examples
        --------
        >>> obj = obj.run_harmony(batch_column='sample', reduction='pca')
        """
        from sctidy.integration.harmony import run_harmony
        return run_harmony(self, batch_column=batch_column, reduction=reduction,
                           key_added=key_added, random_seed=random_seed, theta=theta,
                           lamb=lamb, sigma=sigma, n_clusters=n_clusters,
                           max_iter_harmony=max_iter_harmony, max_iter_kmeans=max_iter_kmeans,
                           epsilon_harmony=epsilon_harmony, epsilon_cluster=epsilon_cluster,
                           backend=backend, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def run_seurat_integration(self, *, source=None, batch_column, method='cca', reduction='pca',
                        features=None, dims=30, k_anchor=5, k_score=30, k_filter=None,
                        max_features=200, l2_norm=True, dims_to_integrate=None, k_weight=100,
                        sd_weight=1., reference=None, sample_tree=None, preserve_order=False,
                        weight_reduction=None, normalization_method='LogNormalize',
                        nn_method='exact', key_added=None, overwrite=False, inplace=False,
                        max_dense_bytes=4294967296, scale_source=None) -> 'sctidy_object':
        """Delegate Seurat 6.0.1 CCA/RPCA integration; see sc_seurat_integration.run_seurat_integration.

        Parameters
        ----------
        source : default None
            Explicit nonnegative LogNormalize expression (Seurat ``data`` layer, e.g.
            ``'layer:lognorm'``), never counts. ``None`` picks the one source registered as
            natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none.
        batch_column : required
            Existing obs column whose values define the batches (Seurat layers from ``split``).
        method : default 'cca'
            ``'cca'`` (CCAIntegration) or ``'rpca'`` (RPCAIntegration).
        reduction : default 'pca'
            Lowercase reduction name of the embedding to integrate (Seurat ``orig.reduction``).
        features : default None
            Explicit unique ordered feature sequence present in ``source``; ``None`` uses bool
            ``var['highly_variable']`` in var order.
        dims : default 30
            Positive integer; dimensions ``1:dims`` are used for anchor finding. Every batch needs
            more than ``dims`` cells.
        k_anchor : default 5
            Positive integer (Seurat ``k.anchor``); ``max(k_anchor, k_score) + 1`` must not exceed
            the smallest batch.
        k_score : default 30
            Positive integer (Seurat ``k.score``).
        k_filter : default None
            Positive integer (Seurat ``k.filter``) or ``None`` for disabled (Seurat ``NA``); must
            be ``None`` for ``'rpca'``.
        max_features : default 200
            Positive integer (Seurat ``max.features``), used when filtering anchors.
        l2_norm : default True
            Bool (Seurat ``l2.norm``); L2-normalise the anchor space.
        dims_to_integrate : default None
            ``None`` (all embedding columns) or unique 1-based column indices; indices beyond the
            width reset to all columns with a warning.
        k_weight : default 100
            Positive integer (Seurat ``k.weight``), at most the smallest batch size.
        sd_weight : default 1.0
            Positive real (Seurat ``sd.weight``).
        reference : default None
            ``None`` (all batches) or a sequence of existing batch labels; only pairs including a
            reference batch are searched.
        sample_tree : default None
            Optional R merge matrix whose negative entries are 1-based batch positions; ``None``
            builds it from anchor similarity with R ``hclust``.
        preserve_order : default False
            Bool (Seurat ``preserve.order``); if False, merge pairs are swapped by size.
        weight_reduction : default None
            Only ``None`` (Seurat default) is implemented.
        normalization_method : default 'LogNormalize'
            Only ``'LogNormalize'`` is accepted; ``'SCT'`` raises.
        nn_method : default 'exact'
            Only ``'exact'`` is accepted (Annoy is not ported).
        key_added : default None
            Output obsm key; ``None`` gives ``X_integrated_cca`` or ``X_integrated_rpca``.
            Nonblank, no whitespace or slash.
        overwrite : default False
            Allow replacing an existing ``obsm[key_added]``.
        inplace : default False
            Modify and return ``data`` instead of an independent copy.
        max_dense_bytes : default 4294967296
            Positive integer memory budget checked before dense matrices are materialised.
        scale_source : default None
            ``None`` recomputes scale.data from ``source`` (no regression). For ``method='cca'`` an
            explicit source (``'X'``, ``'raw'`` or ``'layer:<key>'``, e.g. ``'layer:scaled'``)
            holding the Seurat scale.data values, possibly regressed, for every ``features`` entry;
            values must be finite. Must be ``None`` for ``'rpca'`` (Seurat 6.0.1 RPCAIntegration
            rescales each batch without regression).

        Returns
        -------
        Object of the input type with the integrated embedding in ``obsm[key_added]`` (width of the
        used ``dims_to_integrate``) and a record under
        ``uns['sctidy']['integration']['run_seurat_integration'][key_added]`` (method id, effective
        parameters, batch order and sizes, sample tree, anchor counts); the integrated embedding
        becomes the default reduction (``uns['sctidy']['defaults']['reduction']``).

        Examples
        --------
        >>> obj = obj.run_seurat_integration(source='layer:lognorm', batch_column='sample', method='rpca', dims=30)
        """
        from sctidy.integration.seurat_integration import run_seurat_integration
        return run_seurat_integration(
            self, source=source, batch_column=batch_column, method=method, reduction=reduction,
            features=features, dims=dims, k_anchor=k_anchor, k_score=k_score, k_filter=k_filter,
            max_features=max_features, l2_norm=l2_norm, dims_to_integrate=dims_to_integrate,
            k_weight=k_weight, sd_weight=sd_weight, reference=reference, sample_tree=sample_tree,
            preserve_order=preserve_order, weight_reduction=weight_reduction,
            normalization_method=normalization_method, nn_method=nn_method, key_added=key_added,
            overwrite=overwrite, inplace=inplace, max_dense_bytes=max_dense_bytes,
            scale_source=scale_source)

    @single_threaded
    def run_sctransform(self, *, source=None, library_column=None, n_cells=5000, n_genes=2000, min_cells=5,
                    n_top_genes=3000, variable_features_rv_th=1.3, clip_range=None,
                    do_correct_umi=True, do_center=True, do_scale=False, vars_to_regress=None,
                    conserve_memory=False, residual_features=None, return_only_var_genes=True,
                    random_seed=1448145, key_added='sct', max_dense_bytes=4294967296,
                    chunk_size=None, inplace=False, overwrite=False) -> 'sctidy_object':
        """Delegate Seurat 6.0.1 SCTransform(vst.flavor="v2"); see sc_sctransform.run_sctransform.

        Parameters
        ----------
        source : default None
            Counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) whose feature axis exactly
            matches main ``var``; cannot be an output layer of the same key. ``None`` picks the
            source registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``,
            else ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : default None
            Optional complete obs column; it must contain exactly one library (multi-layer
            SCTransform is not ported).
        n_cells : default 5000
            Integer >= 1: number of cells sampled for step-1 model fitting (``min(n_cells, number
            of cells)``).
        n_genes : default 2000
            Integer >= 1: number of genes sampled for step-1 fitting, or ``None`` for no gene
            subsampling.
        min_cells : default 5
            Integer >= 1: genes detected in fewer cells are not modelled (NaN attributes, zero
            corrected counts).
        n_top_genes : default 3000
            Integer >= 1: number of variable features by residual variance, or ``None`` to select
            by ``variable_features_rv_th``.
        variable_features_rv_th : default 1.3
            Finite residual-variance threshold used when ``n_top_genes=None``.
        clip_range : default None
            Two real bounds for clipping the scale.data residuals; ``None`` uses ``+/- sqrt(n_cells
            / 30)`` (statistics always use ``+/- sqrt(n_cells)``).
        do_correct_umi : default True
            Bool. ``True`` writes corrected counts; ``False`` stores the input counts in
            ``<key>_counts`` (only with ``return_only_var_genes=True``).
        do_center : default True
            Must be ``True``; ``False`` is not reproduced and raises.
        do_scale : default False
            Must be ``False``; ``True`` is not reproduced and raises.
        vars_to_regress : default None
            Must be ``None``; regression is not reproduced.
        conserve_memory : default False
            Must be ``False``; memory is bounded instead by ``max_dense_bytes`` and chunking.
        residual_features : default None
            Must be ``None``; not reproduced.
        return_only_var_genes : default True
            Bool. ``True`` stores scale.data for the variable features only; ``False`` for all
            modelled genes.
        random_seed : default 1448145
            Integer in [0, 2**31): R ``set.seed`` value for step-1 cell and gene sampling.
        key_added : default 'sct'
            Nonblank prefix without whitespace or ``/`` for the output names.
        max_dense_bytes : default 4294967296
            Positive integer limit on dense allocations (scale.data output plus one gene chunk);
            exceeding it raises.
        chunk_size : default None
            Positive integer number of genes per output chunk, or ``None`` to derive it from
            ``max_dense_bytes``. Results do not depend on it.
        inplace : default False
            Bool. ``True`` writes into the input and returns it.
        overwrite : default False
            Bool. Required if any output layer, obsm entry, var column or record for ``key_added``
            exists.

        Returns
        -------
        Same type as ``data`` with the SCT layers, ``obsm['<key>_scale_data']``, ``var`` columns
        and record.

        Examples
        --------
        >>> obj = obj.run_sctransform(source='layer:counts', n_top_genes=3000)
        """
        from sctidy.pp.sctransform import run_sctransform
        return run_sctransform(
            self, source=source, library_column=library_column, n_cells=n_cells, n_genes=n_genes,
            min_cells=min_cells, n_top_genes=n_top_genes,
            variable_features_rv_th=variable_features_rv_th, clip_range=clip_range,
            do_correct_umi=do_correct_umi, do_center=do_center, do_scale=do_scale,
            vars_to_regress=vars_to_regress, conserve_memory=conserve_memory,
            residual_features=residual_features, return_only_var_genes=return_only_var_genes,
            random_seed=random_seed, key_added=key_added, max_dense_bytes=max_dense_bytes,
            chunk_size=chunk_size, inplace=inplace, overwrite=overwrite)

    @single_threaded
    def prepare_velocity_input(self, velocity_data, *, source=None, spliced_source=None,
                             unspliced_source=None, obs_ids=None, feature_ids=None,
                             barcode_map=None, cell_policy='exact', gene_policy='exact',
                             overwrite=False, inplace=False, invert=False) -> 'sctidy_object':
        """Attach aligned counts on a copy; no velocity inference or saving.

        Parameters
        ----------
        velocity_data : required
            Donor AnnData or ``sctidy_object`` holding the splice counts.
        source : default None
            Target count matrix copied to X: ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported).
            ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
        spliced_source : default None
            Donor spliced counts: ``'X'`` or ``'layer:<key>'``. Must be given: ``None`` raises,
            because the registry has no spliced/unspliced kind and layers are not guessed.
        unspliced_source : default None
            Donor unspliced counts: ``'X'`` or ``'layer:<key>'``. Must be given: ``None`` raises,
            because the registry has no spliced/unspliced kind and layers are not guessed.
        obs_ids : default None
            Optional target cell IDs to keep; ``None`` uses all target cells.
        feature_ids : default None
            Optional target feature IDs to keep; ``None`` uses all target features.
        barcode_map : default None
            Plain dict mapping donor cell IDs to target cell IDs; unmapped donor IDs are used
            unchanged.
        cell_policy : default 'exact'
            ``'exact'`` (every requested target cell must exist in the donor) or ``'intersection'``
            (drop unmatched cells).
        gene_policy : default 'exact'
            ``'exact'`` or ``'intersection'``, as for cells.
        overwrite : default False
            Bool; allow replacing existing ``spliced``/``unspliced`` layers and the preparation
            record.
        inplace : default False
            Must be ``False``; ``True`` raises an error.
        invert : default False
            Keep the complement of each supplied selection in original order: ``obs_ids`` and
            ``feature_ids`` independently on the target axes. Empty lists and all-false masks keep
            all; repeated exclusions count once. Selecting an entire axis or supplying no selection
            raises ``ValueError``.

        Returns
        -------
        AnnData (or ``sctidy_object`` when ``data`` is one) with aligned cells/features, counts in
        X, ``spliced``/``unspliced`` layers, and a record (alignment counts, cell/feature support,
        barcode mapping, inherited-status table) in
        ``uns['sctidy']['analyses']['prepare_velocity_input']``.

        Examples
        --------
        >>> obj = obj.prepare_velocity_input(velocity_adata, source='layer:counts', spliced_source='layer:spliced', unspliced_source='layer:unspliced', cell_policy='intersection')
        """
        from sctidy.trajectory.velocity_analysis import prepare_velocity_input
        return prepare_velocity_input(
            self, velocity_data, source=source, spliced_source=spliced_source,
            unspliced_source=unspliced_source, obs_ids=obs_ids, feature_ids=feature_ids,
            barcode_map=barcode_map, cell_policy=cell_policy, gene_policy=gene_policy,
            overwrite=overwrite, inplace=inplace, invert=invert)

    @single_threaded
    def add_velocity_layers_from_loom(self, loom_files, *, sample_column='sample_id',
                                  gene_attribute='Gene', var_column=None,
                                  layers=('spliced', 'unspliced'),
                                  min_cell_fraction=0.9, overwrite=False) -> 'sctidy_object':
        """Add spliced/unspliced (optionally ambiguous) count layers from existing velocyto loom files.

        Parameters
        ----------
        loom_files : required
            One loom path (all cells from one sample), or a mapping ``sample -> loom path`` whose
            keys are values of ``obs[sample_column]`` (e.g. from ``find_loom_paths``).
        sample_column : default 'sample_id'
            Obs column naming the sample of each cell; used with a mapping of looms.
        gene_attribute : default 'Gene'
            ``'Gene'`` (symbols) or ``'Accession'`` (Ensembl IDs without version).
        var_column : default None
            Var column with the gene names or IDs to match; ``None`` uses ``var_names``.
        layers : default ('spliced', 'unspliced')
            Loom layers to add; must contain ``spliced`` and ``unspliced``; add ``'ambiguous'`` if
            needed.
        min_cell_fraction : default 0.9
            Error when fewer than this fraction of a sample's cells is found in its loom.
        overwrite : default False
            Bool; allow replacing existing splice layers.

        Returns
        -------
        ``sctidy_object`` with integer sparse ``spliced``/``unspliced`` (and ``ambiguous`` if
        requested) layers and a record in ``uns['sctidy']['analyses']['velocity_loom']``; X,
        embeddings and graphs are unchanged.

        Examples
        --------
        >>> obj = obj.add_velocity_layers_from_loom({'S1': 'velocyto/S1.loom', 'S2': 'velocyto/S2.loom'})
        """
        from sctidy.trajectory.velocity_loom import add_velocity_layers_from_loom
        return add_velocity_layers_from_loom(
            self, loom_files, sample_column=sample_column, gene_attribute=gene_attribute,
            var_column=var_column, layers=layers, min_cell_fraction=min_cell_fraction,
            overwrite=overwrite)

    @single_threaded
    def run_velocity(self, *, method='scvelo', n_jobs=1, random_seed=42,
                    min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30,
                    dynamical=False, counts_source='layer:counts', velocity_data=None,
                    spliced_source=None, unspliced_source=None, barcode_map=None,
                    cell_policy='exact', gene_policy='exact', add_metrics=True,
                    overwrite=False, inplace=False) -> 'sctidy_object':
        """Delegate copy-only stochastic velocity; inplace=True is always rejected; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        method : default 'scvelo'
            Only ``'scvelo'`` (stochastic) is supported; other values raise
            ``NotImplementedError``.
        n_jobs : default 1
            Only ``1`` is supported in this release.
        random_seed : default 42
            Integer in [0, 2**32 - 1] for NumPy/Python RNG, PCA and neighbors.
        min_shared_counts : default 20
            Integer >= 0 passed to scVelo ``filter_and_normalize``.
        n_top_genes : default 2000
            Integer >= 2 number of Seurat-flavor HVGs (must not exceed genes left after filtering);
            ``None`` skips HVG selection.
        n_pcs : default 30
            Number of principal components; must be smaller than retained cells and genes.
        n_neighbors : default 30
            Neighbor count (integer >= 2, smaller than the number of cells) for neighbors and
            moments.
        dynamical : default False
            Only ``False``; ``True`` raises ``NotImplementedError``.
        counts_source : default 'layer:counts'
            ``'X'`` or ``'layer:<key>'`` holding raw integer counts written (filtered, normalized,
            log1p) to output X; cannot be a spliced/unspliced or model output layer.
        velocity_data : default None
            Optional donor AnnData or ``sctidy_object`` with the splice counts; when given,
            ``prepare_velocity_input`` runs first. ``None`` expects ``spliced``/``unspliced``
            layers in ``data``.
        spliced_source : default None
            Donor spliced counts (``'X'`` or ``'layer:<key>'``); required with ``velocity_data``,
            otherwise must be ``None``.
        unspliced_source : default None
            Donor unspliced counts (``'X'`` or ``'layer:<key>'``); required with ``velocity_data``,
            otherwise must be ``None``.
        barcode_map : default None
            Passed to ``prepare_velocity_input``; only with ``velocity_data``.
        cell_policy : default 'exact'
            Passed to ``prepare_velocity_input`` (``'exact'`` or ``'intersection'``); only with
            ``velocity_data``.
        gene_policy : default 'exact'
            Passed to ``prepare_velocity_input`` (``'exact'`` or ``'intersection'``); only with
            ``velocity_data``.
        add_metrics : default True
            Bool; compute ``velocity_confidence`` (with ``velocity_length``,
            ``velocity_confidence_transition``) and ``velocity_pseudotime`` (with ``root_cells``,
            ``end_points``) in ``obs``.
        overwrite : default False
            Bool; allow replacing existing velocity, PCA, neighbors, HVG and related output
            namespaces in the returned copy (the input is never modified). A processed object that
            already has ``X_pca``/neighbors needs ``overwrite=True``; the velocity PCA and graph
            are computed on the retained genes and replace them in the copy.
        inplace : default False
            Must be ``False``; ``True`` raises an error (copy-only).

        Returns
        -------
        AnnData (or ``sctidy_object``) restricted to the retained genes, with log1p X, layers
        ``Ms``, ``Mu``, ``velocity``, ``variance_velocity``, normalized ``spliced``/``unspliced``
        and raw ``spliced_counts``/``unspliced_counts``, ``obsm['X_pca']``, neighbors graphs,
        ``uns['velocity_graph']``, the ``add_metrics`` columns in ``obs``, and a record in
        ``uns['sctidy']['analyses']['velocity']``.

        Examples
        --------
        >>> obj = obj.run_velocity(counts_source='layer:counts', n_top_genes=2000)
        """
        from sctidy.trajectory.velocity_analysis import run_velocity
        return run_velocity(self, method=method, n_jobs=n_jobs, random_seed=random_seed,
            min_shared_counts=min_shared_counts, n_top_genes=n_top_genes, n_pcs=n_pcs,
            n_neighbors=n_neighbors, dynamical=dynamical, counts_source=counts_source,
            velocity_data=velocity_data, spliced_source=spliced_source,
            unspliced_source=unspliced_source, barcode_map=barcode_map, cell_policy=cell_policy,
            gene_policy=gene_policy, add_metrics=add_metrics, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def plot_rna_velocity(self, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0,
                          point_size=None, point_alpha=None, color_values=None, expression_colors=None, expression_range=None,
                          title=None, axis_labels=True, legend_position='right', figsize=None,
                          show=True, save=None, dpi=300):
        """Read-only scVelo plot(s) on a detached copy; see velocity_analysis.

        Parameters
        ----------
        color : required
            ``obs`` column name, or list/tuple of unique column names (one plot each).
        plot : default 'stream'
            ``'stream'``, ``'grid'``, ``'embedding'`` (scVelo arrows) or ``'umap'`` (plain Scanpy
            embedding).
        reduction : default 'umap'
            Reduction name of the embedding (``obsm['X_<reduction>']``).
        smooth : default 0.8
            Nonnegative smoothing passed to scVelo stream/grid plots.
        min_mass : default 1.0
            Nonnegative minimum mass passed to scVelo stream/grid plots.
        point_size : default None
            Nonnegative point size, or backend default.
        point_alpha : default None
            Point opacity in (0, 1], or backend default.
        color_values : default None
            Category mapping or ordered colors. Missing labels use the default categorical palette
            (see ``set_default_palette``).
        expression_colors : default None
            Continuous colormap name, object or sequence of at least two colors.
        expression_range : default None
            Increasing finite limits for continuous colors.
        title : default None
            Single title or mapping keyed by color.
        axis_labels : default True
            Keep axis labels and ticks.
        legend_position : default 'right'
            Legend location (right, left, top, bottom or none). None as a string hides colorbars
            too.
        figsize : default None
            Positive (width, height) in inches, default (8, 8).
        show : default True
            Display once after optional export.
        save : default None
            Image path for one column name or directory for a sequence (one PNG per column).
        dpi : default 300
            Positive resolution used only when saving.

        Returns
        -------
        plotnine ggplot for a single colour name, or dict colour -> ggplot for a list/tuple
        (accepts ``+ theme(figure_size=...)``).

        Examples
        --------
        >>> plot = obj.plot_rna_velocity(color='celltype', plot='stream')
        """
        from sctidy.trajectory.velocity_analysis import plot_rna_velocity
        return plot_rna_velocity(self, color=color, plot=plot, reduction=reduction, smooth=smooth,
            min_mass=min_mass, point_size=point_size, point_alpha=point_alpha, color_values=color_values,
            expression_colors=expression_colors, expression_range=expression_range, title=title,
            axis_labels=axis_labels, legend_position=legend_position, figsize=figsize, show=show,
            save=save, dpi=dpi)

    @single_threaded
    def plot_velocity_result(self, *, method, annotation_column, smooth=0.8, min_mass=1.0,
                           time_cmap='coolwarm',
                             point_size=None, point_alpha=None, title=None, axis_labels=True, legend_position='right', show=True,
                             save=None, dpi=300):
        """Read-only method-specific velocity panels; see velocity_analysis.

        Parameters
        ----------
        method : required
            ``'scvelo'`` or ``'velovi'`` (case-insensitive); ``'unitvelo'`` raises an error
            (backend removed).
        annotation_column : required
            ``obs`` column used for the annotation panel and the stream plot colour.
        smooth : default 0.8
            Nonnegative smoothing passed to the stream plot.
        min_mass : default 1.0
            Nonnegative minimum mass passed to the stream plot.
        time_cmap : default 'coolwarm'
            Matplotlib colormap name or ``Colormap`` for the continuous panels.
        point_size : default None
            Nonnegative point size, or backend default.
        point_alpha : default None
            Point opacity in (0, 1], or backend default.
        title : default None
            Shared title or mapping keyed by embedding and stream.
        axis_labels : default True
            Keep axis labels and ticks.
        legend_position : default 'right'
            Legend location (right, left, top, bottom or none). None as a string hides colorbars
            too.
        show : default True
            Display once after optional export.
        save : default None
            Directory for embedding.png and stream.png. File paths are rejected.
        dpi : default 300
            Positive resolution used only when saving.

        Returns
        -------
        dict with ``embedding`` (plotnine composition, 10 x 8 inches) and ``stream`` (ggplot, 8 x 8
        inches).

        Examples
        --------
        >>> plots = obj.plot_velocity_result(method='scvelo', annotation_column='celltype')
        """
        from sctidy.trajectory.velocity_analysis import plot_velocity_result
        return plot_velocity_result(self, method=method, annotation_column=annotation_column,
            smooth=smooth, min_mass=min_mass, time_cmap=time_cmap, point_size=point_size, point_alpha=point_alpha, title=title, axis_labels=axis_labels,
            legend_position=legend_position, show=show, save=save, dpi=dpi)

    @single_threaded
    def run_cellrank_transition(self, *, expression_source='layer:Ms', velocity_source='layer:velocity',
                              neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42,
                              transition_key='cellrank_transition', overwrite=False, inplace=False) -> 'sctidy_object':
        """Delegate deterministic CPU transition calculation on a copy; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        expression_source : default 'layer:Ms'
            ``'layer:<key>'`` with nonnegative finite expression moments aligned to the object.
        velocity_source : default 'layer:velocity'
            ``'layer:<key>'`` with finite velocities aligned to the object.
        neighbors_key : default 'neighbors'
            ``uns`` key of neighbors metadata whose ``connectivities_key``/``distances_key``
            resolve to existing ``obsp`` graphs.
        backward : default False
            Bool; compute the backward kernel.
        n_jobs : default 1
            Only ``1`` is supported in this release.
        random_seed : default 42
            Integer in [0, 2**32 - 1] used only to scope RNG state; the kernel has no Monte Carlo
            sampling.
        transition_key : default 'cellrank_transition'
            ``obsp`` key for the transition matrix; nonblank, no slash, must differ from the input
            graph keys.
        overwrite : default False
            Bool; allow replacing an existing transition output and record.
        inplace : default False
            Must be ``False``; ``True`` raises an error (copy-only).

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsp[transition_key]`` (CSR) and a record in
        ``uns['sctidy']['analyses']['cellrank_transition']``.

        Examples
        --------
        >>> obj = obj.run_cellrank_transition()
        """
        from sctidy.trajectory.cellrank_analysis import run_cellrank_transition
        return run_cellrank_transition(self, expression_source=expression_source,
            velocity_source=velocity_source, neighbors_key=neighbors_key, backward=backward,
            n_jobs=n_jobs, random_seed=random_seed, transition_key=transition_key,
            overwrite=overwrite, inplace=inplace)

    @single_threaded
    def run_cellrank_fate(self, *, terminal_states, transition_key=None,
                       n_jobs=1, overwrite=False, inplace=False) -> 'sctidy_object':
        """Delegate direct absorption probabilities for user-specified terminal barcodes; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        terminal_states : required
            Nonempty dict of state name (nonblank, no slash) -> nonempty sequence of barcodes; sets
            must be unique and disjoint.
        transition_key : default None
            ``obsp`` key of a row-stochastic transition matrix. ``None`` inherits the previous key
            even with ``overwrite=True``, or uses ``'cellrank_transition'`` on the first call.
        n_jobs : default 1
            Only ``1`` is supported in this release.
        overwrite : default False
            New terminal sets automatically replace a verified fate table and record on the same
            transition matrix and ordered cells. Set ``True`` for a changed key or matrix,
            conflicting outputs or legacy records without fingerprints.
        inplace : default False
            Must be ``False``; ``True`` raises an error (copy-only).

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsm['cellrank_fate_probabilities']`` (DataFrame,
        cells x terminal states in input order) and a record in
        ``uns['sctidy']['analyses']['cellrank_fate']`` (including the terminal-state barcode
        table).

        Examples
        --------
        >>> plasma_cells = obj.meta.index[obj.meta['celltype'] == 'Plasma cell'].tolist()
        >>> obj = obj.run_cellrank_fate(terminal_states={'Plasma': plasma_cells})
        """
        from sctidy.trajectory.cellrank_analysis import run_cellrank_fate
        return run_cellrank_fate(self, terminal_states=terminal_states,
            transition_key=transition_key, n_jobs=n_jobs, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def plot_cellrank_result(self, *,
                             title=None, axis_labels=True, legend_position='right', figsize=None,
                             show=True, save=None, dpi=300):
        """Read-only terminal-state and fate-probability plots, displayed as one figure; see cellrank_analysis.

        Parameters
        ----------
        title : default None
            String heading or mapping from terminal_states or fate_probabilities to text.
        axis_labels : default True
            Set False to hide axis labels, tick marks and tick text.
        legend_position : default 'right'
            One of right, left, top, bottom or none.
        figsize : default None
            Positive finite (width, height) tuple in inches of each entry. None keeps the default.
        show : default True
            Display once after optional export.
        save : default None
            Directory for terminal_states.png and fate_probabilities.png. None skips export.
        dpi : default 300
            Positive finite export resolution in dots per inch.

        Returns
        -------
        dict with ``terminal_states`` and ``fate_probabilities`` (plotnine compositions that accept
        ``+ theme(figure_size=...)`` and ``& theme(...)``).

        Examples
        --------
        >>> result = obj.plot_cellrank_result()
        >>> result = obj.plot_cellrank_result(show=False, save='fate')
        """
        from sctidy.trajectory.cellrank_analysis import plot_cellrank_result
        return plot_cellrank_result(self,
            title=title, axis_labels=axis_labels, legend_position=legend_position,
            figsize=figsize, show=show, save=save, dpi=dpi)

    @single_threaded
    def annotate_sc_features(self, *, species=None, from_type='auto', strip_ensembl_version=True,
                           qc_feature_sets=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Maps original feature IDs to gene symbols and derives mitochondrial, ribosomal and
        haemoglobin QC flags from symbol rules (regex for mt/ribo, a fixed symbol list for hb) or
        from explicit feature sets. Expression, IDs and raw annotation are untouched; ambiguous
        mappings give no symbol and a combined label. Lazy or backed arrays are rejected.

        Method form of ``sctidy.pp.features.annotate_sc_features`` applied to this object.

        Parameters
        ----------
        species : default None
            ``'human'`` or ``'mouse'``; ``None`` uses the species recorded on the object (or its
            Ensembl gene IDs) and raises when it is unknown.
        from_type : default 'auto'
            Input ID type: ``'auto'``, ``'ENSEMBL'``, ``'ENTREZID'`` or ``'SYMBOL'``.
        strip_ensembl_version : default True
            Bool; look up Ensembl IDs without their ``.N`` version suffix (``ENSG00000129824.16``
            -> ``ENSG00000129824``); the original IDs are kept. ``False`` only for exact versioned
            lookup.
        qc_feature_sets : default None
            Optional dict with keys among ``'mt'``, ``'ribo'``, ``'hb'``, each a sequence of
            existing feature IDs that replaces the symbol rule for that flag.
        overwrite : default False
            Allow replacing existing annotation columns and record.
        inplace : default False
            Modify and return ``data`` instead of a copy.

        Returns
        -------
        Object of the input type with var columns ``gene_symbol`` (categorical, NA when unmapped or
        ambiguous), ``gene_label``, and float flags ``qc_mt``, ``qc_ribo``, ``qc_hb`` (NaN when no
        symbol), plus a record in ``uns['sctidy']['feature_annotation']``.

        Examples
        --------
        >>> obj = obj.annotate_sc_features(species='human', from_type='SYMBOL')
        """
        from sctidy.pp.features import annotate_sc_features
        return annotate_sc_features(
            self, species=species, from_type=from_type,
            strip_ensembl_version=strip_ensembl_version,
            qc_feature_sets=qc_feature_sets, overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def calculate_qc(self, *, source=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Writes eight per-cell obs columns: ``nCount_<assay>``, ``nFeature_<assay>``, ``pct_mt``,
        ``pct_rb``, ``pct_hb`` and ``pct_mt_unknown``/``pct_rb_unknown``/``pct_hb_unknown``
        (``<assay>`` is ``Spatial`` when ``uns['sctidy']['assay'] == 'Spatial'``, else ``RNA``).
        Percentages are on a 0-100 scale and use the ``qc_mt``/``qc_ribo``/``qc_hb`` feature flags
        of the source feature axis (written by ``annotate_sc_features``); with partially unknown
        flags the confirmed percentage is a lower bound, and zero-total cells get NaN. The QC
        configuration is stored in ``uns['sctidy']['qc']``. Bulk objects are rejected.

        Method form of ``sctidy.qc.metrics.calculate_qc`` applied to this object.

        Parameters
        ----------
        source : default None
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Must hold finite nonnegative
            integers; a source registered as non-counts is rejected, and an unregistered (unknown
            provenance) source triggers a ``UserWarning``. ``raw`` may have its own feature axis
            and its own flag columns. ``None`` picks the source registered as raw counts in
            ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none.
        overwrite : default False
            Python bool. Must be ``True`` when any output column or an existing
            ``uns['sctidy']['qc']`` record is present.
        inplace : default False
            Python bool. ``False`` returns an independent copy; ``True`` writes into the input and
            returns it (views are rejected).

        Returns
        -------
        Same type as ``data`` (``AnnData`` or ``sctidy_object``) with the QC columns and record
        added.

        Examples
        --------
        >>> obj = obj.calculate_qc(source='layer:counts')
        """
        from sctidy.qc.metrics import calculate_qc
        return calculate_qc(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def calculate_gene_qc(self, *, source=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Writes per-feature detection and count summaries to ``var`` without filtering features:
        ``gene_qc_n_cells_detected``, ``gene_qc_pct_cells_detected`` (0-100),
        ``gene_qc_total_counts`` and ``gene_qc_mean_counts``. Zero-total features get valid zeros.
        The configuration is stored in ``uns['sctidy']['gene_qc']``.

        Method form of ``sctidy.qc.metrics.calculate_gene_qc`` applied to this object.

        Parameters
        ----------
        source : default None
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Its feature axis must exactly
            match the main ``var`` axis (a differently indexed ``raw`` is rejected). Non-counts
            registrations are rejected; unknown provenance warns. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        overwrite : default False
            Python bool. Must be ``True`` when any output column or an existing ``gene_qc`` record
            is present.
        inplace : default False
            Python bool. ``False`` returns an independent copy; ``True`` writes into the input and
            returns it (views are rejected).

        Returns
        -------
        Same type as ``data`` with the four ``gene_qc_*`` var columns and record added.

        Examples
        --------
        >>> obj = obj.calculate_gene_qc(source='layer:counts')
        """
        from sctidy.qc.metrics import calculate_gene_qc
        return calculate_gene_qc(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def calculate_qc_metrics(self, *, source=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Runs ``calculate_qc`` and ``calculate_gene_qc`` on an isolated candidate and commits both
        results together, so a failure in either leaves the input unchanged. Counts are not changed
        and nothing is filtered.

        Method form of ``sctidy.qc.metrics.calculate_qc_metrics`` applied to this object.

        Parameters
        ----------
        source : default None
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; must satisfy the requirements
            of both ``calculate_qc`` and ``calculate_gene_qc`` (feature axis identical to main
            ``var``). ``None`` picks the source registered as raw counts in
            ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none.
        overwrite : default False
            Python bool. Must be ``True`` if either the cell-level or gene-level outputs already
            exist.
        inplace : default False
            Python bool. ``True`` writes the obs/var columns and both records into the input and
            returns it.

        Returns
        -------
        Same type as ``data`` with both cell-level and gene-level QC outputs.

        Examples
        --------
        >>> obj = obj.calculate_qc_metrics(source='layer:counts')
        """
        from sctidy.qc.metrics import calculate_qc_metrics
        return calculate_qc_metrics(self, source=source, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def preview_qc(self, *, method='mad', thresholds=None, qc_columns=None,
                  batch_column='sample_id', n_mads=4, directions=None, log_columns=None,
                  min_cells=3, missing='drop', min_diff='auto'):
        """Read-only preview that runs exactly the ``filter_qc`` decision engine with
        ``return_type='report'`` on existing obs metrics; no expression data is read and the input
        is not modified. Parameters have the same meaning as in ``sc_qc_filter.filter_qc``.

        Method form of ``sctidy.qc.metrics.preview_qc`` applied to this object.

        Parameters
        ----------
        method : default 'mad'
            ``'mad'`` (per-batch median absolute deviation bounds) or ``'fixed'`` (explicit
            thresholds).
        thresholds : default None
            For ``method='fixed'``: nonempty dict ``{metric: (lower, upper)}`` with finite bounds
            or ``None`` for an open side (at least one bound). Must be ``None`` for ``'mad'``.
        qc_columns : default None
            For ``'mad'``: obs metric columns to evaluate. ``None`` uses ``nFeature_RNA``,
            ``nCount_RNA`` and ``pct_mt``, or for spatial spots (``uns['sctidy']['assay'] ==
            'Spatial'``) only ``nFeature_Spatial`` and ``nCount_Spatial`` (no ``pct_mt`` unless
            listed). Must be ``None`` for ``'fixed'``.
        batch_column : default 'sample_id'
            Obs column whose values define batches for per-batch MAD bounds (nonmissing strings or
            numbers of one kind). The default gives per-sample bounds, as ``filter_qc`` applies
            them; ``None`` treats all cells as one batch. A column absent from ``obs`` raises and
            names it; pass ``None`` or the column that labels the samples.
        n_mads : default 4
            Finite positive number of scaled MADs (MAD x 1.4826) from the median.
        directions : default None
            For ``'mad'``: one of ``'both'``, ``'lower'``, ``'higher'``, either as a single string
            or as a dict covering exactly the selected metrics. ``None`` uses ``'both'`` for count
            metrics and ``'higher'`` for others.
        log_columns : default None
            For ``'mad'``: subset of metrics evaluated on the ``log10(x + 1)`` scale. ``None`` uses
            the count metrics among the selected ones.
        min_cells : default 3
            Integer >= 1: minimum number of non-missing values per batch and metric for MAD bounds;
            fewer raises an error.
        missing : default 'drop'
            Handling of missing metric values: ``'drop'`` (cell is removed), ``'keep'`` (cell kept
            unless it is an outlier on another metric) or ``'error'`` (raise).
        min_diff : default 'auto'
            MAD method only. Minimum distance of a MAD bound from the batch median, on the
            evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'`` sets 1 percentage point
            for ``pct_mt`` when it is selected: in single-nucleus data most nuclei have ``pct_mt``
            near 0, so the plain MAD upper bound collapses to about 0 and removes many nuclei.
            ``None`` keeps the plain MAD bounds (scuttle default); a dict ``{metric: value}``
            (finite, >= 0) sets it per selected metric. Widened bounds are marked
            ``min_diff_applied`` in the audit thresholds and reported in one warning.

        Returns
        -------
        ``dict`` report with keys ``config`` (settings and counts before/kept/removed),
        ``thresholds`` (DataFrame of per-batch, per-metric bounds on the evaluation and raw
        scales), ``cells`` (per-cell DataFrame with metric values, lower/upper/missing flags,
        ``keep``, ``is_outlier``, ``has_missing``, ``reasons``) and ``summary`` (per-batch
        before/kept/removed counts).

        Examples
        --------
        >>> qc_report = obj.preview_qc(method='mad', batch_column='sample', n_mads=4)
        """
        from sctidy.qc.metrics import preview_qc
        return preview_qc(self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing, min_diff=min_diff)

    @single_threaded
    def filter_qc(self, *, method='mad', thresholds=None, qc_columns=None,
                 batch_column='sample_id', n_mads=4, directions=None, log_columns=None,
                 min_cells=3, missing='drop', overwrite=False, inplace=False, return_type='object',
                 min_diff='auto'):
        """Removes cells whose obs QC metrics fall outside fixed inclusive bounds or outside per-batch
        MAD bounds (median +/- ``n_mads`` x 1.4826 x MAD; cells strictly beyond the bound are
        outliers). QC metrics are not computed here. The audit (config, thresholds table, per-cell
        table and per-batch summary) is stored in ``uns['sctidy']['qc_filter']``. Existing graphs
        are only subset, not recomputed; a warning is issued when cells are removed and downstream
        results are inherited.

        Method form of ``sctidy.qc.filtering.filter_qc`` applied to this object.

        Parameters
        ----------
        method : default 'mad'
            ``'mad'`` (per-batch MAD outlier bounds) or ``'fixed'`` (explicit inclusive
            thresholds).
        thresholds : default None
            Required for ``'fixed'``: nonempty dict ``{metric: (lower, upper)}`` with finite real
            bounds, ``None`` for an open side, at least one bound, and ``lower <= upper``. Must be
            ``None`` for ``'mad'``.
        qc_columns : default None
            For ``'mad'``: unique obs metric columns to evaluate (real numeric, no inf). ``None``
            uses ``nFeature_RNA``, ``nCount_RNA`` and ``pct_mt``, or for spatial spots
            (``uns['sctidy']['assay'] == 'Spatial'``) only ``nFeature_Spatial`` and
            ``nCount_Spatial`` (no ``pct_mt`` unless listed). Must be ``None`` for ``'fixed'``
            (metrics come from ``thresholds``).
        batch_column : default 'sample_id'
            Obs column defining batches for per-batch bounds; values must be nonmissing and all
            strings or all numbers. The default gives per-sample bounds, as in ``preview_qc_mad``
            and ``run_qc_report``; ``None`` treats all cells as one batch. A column absent from
            ``obs`` raises and names it; pass ``None`` or the column that labels the samples.
        n_mads : default 4
            Finite positive real: number of scaled MADs from the median.
        directions : default None
            For ``'mad'``: ``'both'``, ``'lower'`` or ``'higher'``, given as one string for all
            metrics or as a dict covering exactly the selected metrics. ``None`` uses ``'both'``
            for ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise. Must be ``None`` for
            ``'fixed'``.
        log_columns : default None
            For ``'mad'``: subset of the selected metrics evaluated on the ``log10(x + 1)`` scale
            (values must be > -1). ``None`` uses the ``nCount_*``/``nFeature_*`` metrics among
            them; an empty sequence disables log scaling. Must be ``None`` for ``'fixed'``.
        min_cells : default 3
            Integer >= 1 (MAD only): minimum non-missing values per batch and metric; fewer raises
            an error.
        missing : default 'drop'
            Missing metric values: ``'drop'`` removes the cell, ``'keep'`` keeps it (unless it is
            an outlier on another metric), ``'error'`` raises.
        overwrite : default False
            Python bool. Must be ``True`` when a ``qc_filter`` record already exists.
        inplace : default False
            Python bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced by
            the subset; a native AnnData is subset in place) and returns it. Not allowed with
            ``return_type='report'``.
        return_type : default 'object'
            ``'object'`` (filtered data), ``'report'`` (audit dict only; read-only) or ``'both'``.
        min_diff : default 'auto'
            MAD method only. Minimum distance of a MAD bound from the batch median, on the
            evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'`` sets 1 percentage point
            for ``pct_mt`` when it is selected: in single-nucleus data most nuclei have ``pct_mt``
            near 0, so the plain MAD upper bound collapses to about 0 and removes many nuclei.
            ``None`` keeps the plain MAD bounds (scuttle default); a dict ``{metric: value}``
            (finite, >= 0) sets it per selected metric. Widened bounds are marked
            ``min_diff_applied`` in the audit thresholds and reported in one warning.

        Returns
        -------
        For ``'object'``, the filtered ``AnnData``/``sctidy_object``. For ``'report'``, a ``dict``
        with keys ``config``, ``thresholds``, ``cells`` and ``summary``. For ``'both'``, a ``dict``
        with keys ``object`` and ``report``.

        Examples
        --------
        >>> obj = obj.filter_qc(method='fixed', thresholds={'nCount_RNA': (500, None), 'pct_mt': (None, 20)})
        """
        from sctidy.qc.filtering import filter_qc
        result = filter_qc(
            self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing,
            overwrite=overwrite, inplace=inplace, return_type=return_type, min_diff=min_diff,
        )
        return result

    @single_threaded
    def call_droplet_cells(self, *, raw_droplets, source, library_column,
                         lower=100, retain=float('inf'), null_model='multinomial',
                         n_iter=10000, random_seed=42, batch_size=256, test_ambient=False):
        """For each capture library, pools droplets with ``Total <= lower`` into an ambient profile
        (Simple Good-Turing), computes the multinomial log-likelihood of each tested droplet,
        derives Monte Carlo p-values ``(hits + 1) / (n_iter + 1)`` and applies BH within the
        library to droplets with ``Total > lower``. Retained droplets (``Total >= retain``) enter
        BH with p = 0 while keeping their reported p-value. Read-only.

        Method form of ``sctidy.qc.cell_calling.call_droplet_cells`` applied to this object.

        Parameters
        ----------
        raw_droplets : required
            Must be ``True``: declares that the input holds unfiltered droplet counts (this is not
            a request to read ``AnnData.raw``).
        source : required
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; finite nonnegative integers,
            per-droplet totals <= 2**31-1. A source registered as non-counts is rejected.
        library_column : required
            Obs column with complete nonblank string capture-library labels; each library is
            processed independently.
        lower : default 100
            Integer >= 1. Droplets with ``Total <= lower`` form the ambient pool and are excluded
            from testing and BH.
        retain : default float('inf')
            Number greater than ``lower``; droplets with ``Total >= retain`` are treated as cells
            in BH (p = 0). Infinity disables retention; there is no automatic knee detection.
        null_model : default 'multinomial'
            Only ``'multinomial'`` is supported.
        n_iter : default 10000
            Integer >= 1: number of Monte Carlo draws; the minimum p-value is ``1 / (n_iter + 1)``.
        random_seed : default 42
            Integer >= 0. Combined with a SHA-256 of each library label so each library's random
            stream is independent of the others.
        batch_size : default 256
            Integer >= 1: Monte Carlo draws per batch (further capped at 1,000,000 draw elements).
            Controls memory use.
        test_ambient : default False
            Python bool. ``True`` also tests positive droplets with ``Total <= lower`` for
            diagnostics; they are excluded from BH.

        Returns
        -------
        ``dict`` of DataFrames: ``statistics`` (per droplet: ``library``, ``Total``, ``Tested``,
        ``Retained``, ``log_prob``, ``p_value``, ``Limited``, ``fdr``; the last three are upstream
        EmptyDrops ``LogProb``/``PValue``/``FDR`` renamed), ``ambient`` (per library and feature:
        ``pooled_counts``, ``active``, ``probability``), ``support`` (per-library counts) and
        ``parameters`` (per-library settings and derived seed).

        Examples
        --------
        >>> droplets = obj.call_droplet_cells(raw_droplets=True, source='layer:counts', library_column='sample', lower=100)
        """
        from sctidy.qc.cell_calling import call_droplet_cells
        return call_droplet_cells(self, raw_droplets=raw_droplets, source=source,
            library_column=library_column, lower=lower, retain=retain,
            null_model=null_model, n_iter=n_iter, random_seed=random_seed,
            batch_size=batch_size, test_ambient=test_ambient)

    @single_threaded
    def run_scrublet(self, *, source=None, library_column, n_prin_comps=30,
                    n_neighbors=None, sim_doublet_ratio=2.0,
                    expected_doublet_rate=0.1, threshold=None, min_cells=30,
                    random_seed=42, overwrite=False, inplace=False) -> 'sctidy_object':
        """Runs Scrublet separately for each capture library and writes ``obs['scrublet_score']`` and
        categorical ``obs['scrublet_class']`` (``singlet``/``doublet``); configuration, backend
        defaults, dependency versions, per-library summaries and per-cell records go to
        ``uns['sctidy']['scrublet']``. Zero-count cells and libraries below ``min_cells`` stay
        unassessed; if the automatic threshold fails, scores are kept with NA calls (no fallback
        threshold).

        Method form of ``sctidy.qc.doublets.run_scrublet`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Non-counts
            registrations are rejected; unknown provenance warns. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            Obs column with complete capture-library labels (all nonblank strings or all
            integer-like numbers); each library is scored independently. Sample/donor is not
            assumed to be a capture.
        n_prin_comps : default 30
            Integer >= 1: number of principal components passed to Scrublet.
        n_neighbors : default None
            Positive integer number of neighbours for the KNN graph, or ``None`` for Scrublet's
            default ``round(0.5 * sqrt(n_cells))``.
        sim_doublet_ratio : default 2.0
            Positive finite number of simulated doublets relative to observed cells.
        expected_doublet_rate : default 0.1
            Expected doublet rate strictly between 0 and 1 (a fixed prior, not estimated from
            library size), as a scalar or a mapping covering exactly the observed libraries.
        threshold : default None
            Score threshold in [0, 1] as a scalar or per-library mapping; ``None`` uses Scrublet's
            automatic threshold.
        min_cells : default 30
            Integer >= 1: minimum number of nonzero cells for a library to be scored (eligibility,
            not gene filtering).
        random_seed : default 42
            Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label.
            The global NumPy random state is saved and restored.
        overwrite : default False
            Python bool. Must be ``True`` when Scrublet columns or the ``scrublet`` record already
            exist.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with the Scrublet score/class columns and audit record.

        Examples
        --------
        >>> obj = obj.run_scrublet(source='layer:counts', library_column='sample', expected_doublet_rate=0.08)
        """
        from sctidy.qc.doublets import run_scrublet
        return run_scrublet(self, source=source, library_column=library_column,
            n_prin_comps=n_prin_comps, n_neighbors=n_neighbors,
            sim_doublet_ratio=sim_doublet_ratio,
            expected_doublet_rate=expected_doublet_rate, threshold=threshold,
            min_cells=min_cells, random_seed=random_seed, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def run_scdblfinder(self, *, source=None, library_column, expected_doublet_rate=None,
                       doublet_rate_sd=None, cluster_column=None, n_features=1352, n_components=20,
                       n_artificial=None, n_iter=3, min_cells=30, random_seed=42,
                       n_jobs=1, overwrite=False, inplace=False) -> 'sctidy_object':
        """Delegate to ``sc_doublets.run_scdblfinder``; only ``n_jobs=1`` is supported in this release.

        Parameters
        ----------
        source : default None
            Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the
            source registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``,
            else ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            Obs column with complete capture-library labels (all strings or all integer-like).
        expected_doublet_rate : default None
            Rate strictly between 0 and 1, as a scalar or a mapping covering exactly the observed
            libraries. ``None`` uses the 10x heuristic ``0.008 * n_library_cells / 1000`` (R
            ``dbr.per1k``) as the expected rate; how it is used follows the platform recorded on
            import (``uns['sctidy']['import']['platform']``, set by ``load_samples``):
            ``'10x_chromium'`` uses it as R does; another platform makes the threshold data-driven
            (``doublet_rate_sd=1``, printed); no recorded platform uses it with a warning.
        doublet_rate_sd : default None
            R ``dbr.sd``: the tolerance around the expected rate within which the number of called
            doublets is not penalised when the threshold is chosen. ``None`` uses R's ``0.5 * rate
            + 0.025``, or ``1`` for a recorded non-10x platform without ``expected_doublet_rate``;
            a number in (0, 1] is used as given, and ``1`` makes the threshold depend only on the
            classification of artificial doublets (scDblFinder's advice when the rate is unknown).
            Recorded in the audit config (``rate_sd``, ``rate_sd_mode``, ``platform``).
        cluster_column : default None
            Optional obs column of cluster labels; enables the scDblFinder cluster-based doublet
            simulation. ``None`` uses random-pair simulation.
        n_features : default 1352
            Integer >= 3: number of features selected for scoring (highest totals; per-cluster
            interleaving in cluster mode).
        n_components : default 20
            Integer >= 2: number of principal components (capped by the data size).
        n_artificial : default None
            Integer >= 10: number of artificial doublets. ``None`` uses ``min(25000, max(1500,
            ceil(0.8 * n_cells), 10 * n_clusters**2))`` (the cluster term only with
            ``cluster_column``).
        n_iter : default 3
            Integer >= 1: number of classifier training iterations.
        min_cells : default 30
            Integer >= 10: minimum number of nonzero cells for a library to be scored.
        random_seed : default 42
            Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label
            (local generators only).
        n_jobs : default 1
            Only ``1`` is supported in this release.
        overwrite : default False
            Python bool. Must be ``True`` when scDblFinder columns or record already exist.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with the scDblFinder score/class columns and audit record.

        Examples
        --------
        >>> obj = obj.run_scdblfinder(source='layer:counts', library_column='sample', expected_doublet_rate=0.08)
        """
        from sctidy.qc.doublets import run_scdblfinder
        return run_scdblfinder(self, source=source, library_column=library_column,
            expected_doublet_rate=expected_doublet_rate, doublet_rate_sd=doublet_rate_sd,
            cluster_column=cluster_column,
            n_features=n_features, n_components=n_components, n_artificial=n_artificial,
            n_iter=n_iter, min_cells=min_cells, random_seed=random_seed,
            n_jobs=n_jobs, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def remove_doublets(self, *, method='auto', unassessed='keep', inplace=False) -> 'sctidy_object':
        """Removes the cells called ``doublet`` by one backend's own recorded scoring, after
        re-verifying the obs scores and classes against the stored audit. The removal policy is
        recorded under the backend record's ``removal`` key; a warning notes that inherited graphs
        and representations are not recomputed.

        Method form of ``sctidy.qc.doublets.remove_doublets`` applied to this object.

        Parameters
        ----------
        method : default 'auto'
            ``'scrublet'``, ``'scdblfinder'`` or ``'auto'`` (uses the single record present; raises
            if both or neither exist).
        unassessed : default 'keep'
            Cells with NA class: ``'keep'``, ``'drop'`` or ``'error'`` (raise if any exist).
        inplace : default False
            Bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced) and
            returns it.

        Returns
        -------
        Same type as ``data`` without the removed cells.

        Examples
        --------
        >>> obj = obj.remove_doublets(method='scrublet', unassessed='keep')
        """
        from sctidy.qc.doublets import remove_doublets
        return remove_doublets(self, method=method, unassessed=unassessed, inplace=inplace)

    @single_threaded
    def flag_sc_qc(self, *, method='mad', thresholds=None, qc_columns=None,
                 batch_column='sample_id', n_mads=4, directions=None, log_columns=None,
                 min_cells=3, missing='error', review_metrics=None,
                 overwrite=False, inplace=False, min_diff='auto') -> 'sctidy_object':
        """Marks each cell's QC status from existing obs metrics without subsetting. For each metric a
        categorical ``qc_flag_<metric>`` column (``ok``/``low``/``high``/``review``/``missing``) is
        written, plus ``qc_flag`` (non-review failure), ``qc_review`` (high value on a review
        metric; never removed here), ``qc_missing``, ``qc_flag_severity``
        (``pass``/``review``/``fail``) and ``qc_flag_reasons``. Bounds are computed as in
        ``filter_qc`` (fixed inclusive bounds or per-batch MAD with constant 1.4826); the record is
        stored in ``uns['sctidy']['qc_flags']``.

        Method form of ``sctidy.qc.flags.flag_sc_qc`` applied to this object.

        Parameters
        ----------
        method : default 'mad'
            ``'mad'`` or ``'fixed'``.
        thresholds : default None
            For ``'fixed'``: nonempty dict ``{metric: (lower, upper)}`` (finite bounds or ``None``,
            at least one bound). Must be ``None`` for ``'mad'``.
        qc_columns : default None
            For ``'mad'``: obs metric columns. ``None`` uses ``nFeature_RNA``, ``nCount_RNA`` and
            ``pct_mt``, or for spatial spots (``uns['sctidy']['assay'] == 'Spatial'``) only
            ``nFeature_Spatial`` and ``nCount_Spatial`` (no ``pct_mt`` unless listed). Must be
            ``None`` for ``'fixed'``.
        batch_column : default 'sample_id'
            Obs column defining batches for per-batch bounds (default: per-sample bounds, as in
            ``filter_qc``); ``None`` uses one batch. A column absent from ``obs`` raises and names
            it; pass ``None`` or the column that labels the samples.
        n_mads : default 4
            Finite positive number of scaled MADs.
        directions : default None
            For ``'mad'``: ``'both'``, ``'lower'`` or ``'higher'`` as one string or a dict covering
            exactly the metrics. ``None`` uses ``'both'`` for count metrics and ``'higher'``
            otherwise.
        log_columns : default None
            For ``'mad'``: subset of metrics evaluated on ``log10(x + 1)``. ``None`` uses the count
            metrics among them.
        min_cells : default 3
            Integer >= 1 (MAD only): minimum non-missing values per batch and metric; fewer raises.
        missing : default 'error'
            ``'error'`` (raise if any selected metric is missing) or ``'flag'`` (mark the value
            ``missing`` and set ``qc_missing``).
        review_metrics : default None
            Subset of the selected metrics whose high outliers are review-only instead of failures.
            ``None`` uses the ``nCount_*``/``nFeature_*`` metrics among them.
        overwrite : default False
            Python bool. Must be ``True`` when flag output columns or a ``qc_flags`` record already
            exist (this run's flag columns and the per-metric columns of the recorded previous run
            are then dropped first; other ``qc_flag_*`` columns are kept).
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.
        min_diff : default 'auto'
            MAD method only. Minimum distance of a MAD bound from the batch median, on the
            evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'`` sets 1 percentage point
            for ``pct_mt`` when it is selected: in single-nucleus data most nuclei have ``pct_mt``
            near 0, so the plain MAD upper bound collapses to about 0 and removes many nuclei.
            ``None`` keeps the plain MAD bounds (scuttle default); a dict ``{metric: value}``
            (finite, >= 0) sets it per selected metric. Widened bounds are marked
            ``min_diff_applied`` in the audit thresholds and reported in one warning.

        Returns
        -------
        Same type as ``data`` with the flag columns in ``obs`` and ``uns['sctidy']['qc_flags']``
        (keys ``config``, ``thresholds``, ``summary``).

        Examples
        --------
        >>> obj = obj.flag_sc_qc(method='mad', batch_column='sample')
        """
        from sctidy.qc.flags import flag_sc_qc
        return flag_sc_qc(
            self, method=method, thresholds=thresholds, qc_columns=qc_columns,
            batch_column=batch_column, n_mads=n_mads, directions=directions,
            log_columns=log_columns, min_cells=min_cells, missing=missing,
            review_metrics=review_metrics, overwrite=overwrite, inplace=inplace, min_diff=min_diff,
        )

    @single_threaded
    def filter_flagged_cells(self, *, flag_column='qc_flag', review_column='qc_review',
                           exclude_review=False, sample_column=None,
                           overwrite=False, inplace=False) -> 'sctidy_object':
        """Subsets cells using only the explicitly named boolean flag columns; review-only cells are
        kept by default. A per-sample audit is stored in ``uns['sctidy']['qc_flag_filter']`` and a
        warning notes that inherited graphs and representations require reassessment. Nothing is
        saved automatically.

        Method form of ``sctidy.qc.flags.filter_flagged_cells`` applied to this object.

        Parameters
        ----------
        flag_column : default 'qc_flag'
            Existing nonmissing boolean obs column; ``True`` cells are removed.
        review_column : default 'qc_review'
            Existing nonmissing boolean obs column used only when ``exclude_review=True``.
        exclude_review : default False
            Python bool. ``True`` also removes cells flagged in ``review_column`` and, if present,
            in ``qc_missing``.
        sample_column : default None
            Obs column used for per-sample counts in the audit; ``None`` gives one ``all_cells``
            group. Cannot be ``flag``, ``review``, ``keep`` or ``reasons``.
        overwrite : default False
            Python bool. Must be ``True`` when a ``qc_flag_filter`` record already exists.
        inplace : default False
            Python bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced)
            and returns it.

        Returns
        -------
        Same type as ``data``, subset to the kept cells, with the audit (keys ``config``,
        ``summary``, ``reasons``, ``cells``) in ``uns['sctidy']['qc_flag_filter']``.

        Examples
        --------
        >>> obj = obj.filter_flagged_cells(sample_column='sample')
        """
        from sctidy.qc.flags import filter_flagged_cells
        return filter_flagged_cells(
            self, flag_column=flag_column, review_column=review_column,
            exclude_review=exclude_review, sample_column=sample_column,
            overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def summarize_cell_retention(self, *, sample_column=None):
        """Counts each cell once across the current object and the recorded ``qc_filter``,
        ``qc_flag_filter`` and ``scrublet`` audits, and reports why absent cells were removed.
        Missing stage history is reported as ``unknown``, never inferred. Read-only.

        Method form of ``sctidy.qc.flags.summarize_cell_retention`` applied to this object.

        Parameters
        ----------
        sample_column : default None
            Existing obs column providing sample labels (also read from recorded audits when
            present; conflicting labels are reported). ``None`` assigns all cells to ``all_cells``;
            removed cells without a recorded label get ``unknown``.

        Returns
        -------
        ``dict`` with keys ``cells`` (per-cell DataFrame: ``sample_id``, ``current``,
        ``qc_status``, ``doublet_status``, ``removed_by``), ``summary`` (counts by sample and
        status), ``stages`` (counted universe, retained and removal-reason counts),
        ``chain_verified`` (bool), ``reconciles`` (bool) and ``conflicts`` (DataFrame of
        ``cell_id``, ``issue``, ``detail``).

        Examples
        --------
        >>> retention = obj.summarize_cell_retention(sample_column='sample')
        """
        from sctidy.qc.flags import summarize_cell_retention
        return summarize_cell_retention(self, sample_column=sample_column)

    @single_threaded
    def annotate_cells_manual(self, *, groupby=None, mapping, column, evidence=None,
                            unmapped='keep', uncertain_label='Uncertain',
                            overwrite=True, inplace=False) -> 'sctidy_object':
        """Assigns user-declared labels to groups of an existing ``obs`` column and records the
        mapping table and evidence in ``uns['sctidy']['manual_annotation'][column]``. No
        marker-based naming is performed; the ``groupby`` column is kept. Returns a new object
        unless ``inplace=True``.

        Method form of ``sctidy.annotation.manual_labels.annotate_cells_manual`` applied to this object.

        Parameters
        ----------
        groupby : default None
            Existing ``obs`` column with string group labels or NA (numeric labels are rejected).
            ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
            ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none
            is recorded.
        mapping : required
            Mapping of observed group labels to non-blank string labels; keys not present in
            ``groupby`` are rejected.
        column : required
            Output ``obs`` column; must differ from ``groupby``, ``'obs_id'`` and the active
            identity column.
        evidence : default None
            Optional evidence per group: a mapping group -> non-blank string, or a DataFrame with
            unique ``group`` and ``evidence`` columns.
        unmapped : default 'keep'
            Handling of groups absent from ``mapping``: ``'keep'`` (keep the group label),
            ``'uncertain'`` (use ``uncertain_label``), ``'na'`` (write NA) or ``'error'``.
        uncertain_label : default 'Uncertain'
            Non-blank label used when ``unmapped='uncertain'``.
        overwrite : default True
            Python bool; required to replace an existing output column or annotation record.
        inplace : default False
            Python bool; write into the input and return it instead of a copy.

        Returns
        -------
        Object of the input type with the label column and the ``manual_annotation`` record
        (mapping table with ``group``, ``label``, ``evidence``, ``uncertain``, ``n_cells``).

        Examples
        --------
        >>> obj = obj.annotate_cells_manual(groupby='seurat_louvain_res_0_5', mapping={'0': 'T cell', '1': 'B cell', '2': 'Monocyte'}, column='celltype_manual')
        """
        from sctidy.annotation.manual_labels import annotate_cells_manual
        return annotate_cells_manual(
            self, groupby=groupby, mapping=mapping, column=column, evidence=evidence,
            unmapped=unmapped, uncertain_label=uncertain_label,
            overwrite=overwrite, inplace=inplace,
        )

    @single_threaded
    def summarize_celltype_qc(self, *, sample_column=None, cell_type_column=None,
                            qc_flag_column='qc_flag', qc_review_column='qc_review',
                            qc_missing_column='qc_missing',
                            doublet_column='scrublet_class', missing='error'):
        """Counts QC-flagged, review, QC-missing, doublet and unassessed cells per observed sample by
        cell-type group. Descriptive only; never removes cells. QC or doublet columns that are
        absent give NA counts, but at least one must be present. Read-only.

        Method form of ``sctidy.annotation.manual_labels.summarize_celltype_qc`` applied to this object.

        Parameters
        ----------
        sample_column : default None
            ``obs`` column with sample labels. ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; it raises when there is none or several.
        cell_type_column : default None
            ``obs`` column with cell-type labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        qc_flag_column : default 'qc_flag'
            Optional non-missing bool ``obs`` column counted as QC failures (``n_qc_fail``).
        qc_review_column : default 'qc_review'
            Optional non-missing bool ``obs`` column counted as ``n_qc_review``.
        qc_missing_column : default 'qc_missing'
            Optional non-missing bool ``obs`` column counted as ``n_qc_missing``.
        doublet_column : default 'scrublet_class'
            Optional ``obs`` column with ``'singlet'``/``'doublet'``/NA; gives ``n_doublet`` and
            ``n_unassessed`` (NA).
        missing : default 'error'
            Missing sample or cell-type labels: ``'error'`` or ``'exclude'``.

        Returns
        -------
        ``DataFrame`` with ``sample_id``, ``cell_type``, ``n_cells`` and count/percent columns
        ``n_qc_fail``, ``pct_qc_fail``, ``n_qc_review``, ``pct_qc_review``, ``n_qc_missing``,
        ``pct_qc_missing``, ``n_doublet``, ``pct_doublet``, ``n_unassessed``, ``pct_unassessed``
        (percent on 0-100).

        Examples
        --------
        >>> qc_table = obj.summarize_celltype_qc(sample_column='sample', cell_type_column='celltype')
        """
        from sctidy.annotation.manual_labels import summarize_celltype_qc
        return summarize_celltype_qc(
            self, sample_column=sample_column, cell_type_column=cell_type_column,
            qc_flag_column=qc_flag_column, qc_review_column=qc_review_column,
            qc_missing_column=qc_missing_column, doublet_column=doublet_column,
            missing=missing,
        )

    @single_threaded
    def check_sc_input(self, *, source=None, sample_column=None, library_column=None,
                     gene_symbol_column=None, species=None, cell_calling='unknown'):
        """Checks obs/feature IDs and column names, the source registry in ``uns['sctidy']``, the
        declared kind of the selected source (raw counts required), the matrix values (finite,
        non-negative, integer; sparse entries are checked before and after coalescing) and the
        declared annotation columns. It does not mutate the input, infer provenance or compute QC;
        caller errors raise ``TypeError``/``ValueError``, data problems become rows. Backed AnnData
        and lazy matrices are reported, not loaded.

        Method form of ``sctidy.io.input_checks.check_sc_input`` applied to this object.

        Parameters
        ----------
        source : default None
            Source to check: ``'X'``, ``'layer:<name>'`` or ``'raw'``; ``None`` uses the registered
            default source (no counts discovery).
        sample_column : default None
            obs column holding sample identity; checked for missing/blank values. ``None`` adds an
            info row.
        library_column : default None
            obs column holding library/capture identity; checked like ``sample_column``. ``None``
            adds an info row.
        gene_symbol_column : default None
            var column holding gene symbols; values must be non-blank strings. ``None`` adds an
            info row.
        species : default None
            ``'human'``, ``'mouse'`` or ``None`` (info row; no species inference).
        cell_calling : default 'unknown'
            Declared upstream cell calling: ``'unknown'`` (info row), ``'filtered'`` or
            ``'raw_droplets'`` (warning row).

        Returns
        -------
        ``pandas.DataFrame`` with columns ``severity`` (``'error'``, ``'warning'`` or ``'info'``),
        ``check``, ``message`` and ``n_affected`` (nullable integer). An empty table means no
        issues in the checks performed, not downstream readiness.

        Examples
        --------
        >>> issues = obj.check_sc_input(source='layer:counts', sample_column='sample', species='human', cell_calling='filtered')
        """
        from sctidy.io.input_checks import check_sc_input
        return check_sc_input(self, source=source, sample_column=sample_column,
                              library_column=library_column, gene_symbol_column=gene_symbol_column,
                              species=species, cell_calling=cell_calling)

    @single_threaded
    def downsample_cells(self, *, groupby=None, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, rng='numpy') -> 'sctidy_object':
        """Deterministically samples cells stratified by group: a global target with proportional
        allocation (at least one cell per group when the target allows), a per-group fraction, or a
        per-sample balanced cap. Selected cells keep input order; the configuration is recorded in
        ``uns['sctidy']['sampling']``. Balanced sampling does not make samples biological
        replicates.

        Method form of ``sctidy.trajectory.inputs.downsample_cells`` applied to this object.

        Parameters
        ----------
        groupby : default None
            ``obs`` column of strata labels (nonblank strings or finite numbers, no missing or
            boolean values). ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        target_cells : default None
            Positive integer total target (or per-sample cap with ``balance_samples``). Exactly one
            of ``target_cells`` and ``fraction`` is required. A target at or above the cell count
            keeps all cells.
        fraction : default None
            Fraction in (0, 1] sampled within each group (``round(n * fraction)``, at least 1 per
            group). Incompatible with ``balance_samples``.
        balance_samples : default False
            Bool; cap each sample at ``min(target_cells, smallest sample size)`` with
            group-stratified allocation within each sample. Requires ``target_cells`` and
            ``sample_column``.
        sample_column : default None
            ``obs`` column of sample labels; required for ``balance_samples`` and otherwise only
            validated.
        random_seed : default 42
            Integer seed in uint32 range.
        rng : default 'numpy'
            ``'numpy'`` (``numpy.random.default_rng``, first-appearance group order) or ``'r'``
            (reproduces R ``downsample_seurat_cells`` from
            ``r_scripts/build_trajectory_input_from_seurat.R``: R Mersenne-Twister ``sample.int``,
            R factor-level order, per-sample seeds ``random_seed + i``, global fallback with a
            warning when fewer than two samples are present).

        Returns
        -------
        AnnData (or ``sctidy_object``) subset to the sampled cells, with
        ``uns['sctidy']['sampling']`` (mode, grouping, options, seed, input/output counts,
        per-sample quota when balanced).

        Examples
        --------
        >>> obj = obj.downsample_cells(groupby='celltype', target_cells=5000)
        """
        from sctidy.trajectory.inputs import downsample_cells
        return downsample_cells(self, groupby=groupby, target_cells=target_cells, fraction=fraction,
                                balance_samples=balance_samples, sample_column=sample_column,
                                random_seed=random_seed, rng=rng)

    @single_threaded
    def build_trajectory_input(self, *, source=None, groupby=None, min_cells_expressed=20, min_mean_counts=0.1) -> 'sctidy_object':
        """Validates an explicit same-axis count source (finite, nonnegative, integer-valued) and
        keeps genes detected in enough cells and with a high enough mean count; the source itself
        is not modified. Sparse input is not densified.

        Method form of ``sctidy.trajectory.inputs.build_trajectory_input`` applied to this object.

        Parameters
        ----------
        source : default None
            Count matrix: ``'X'`` or ``'layer:<name>'``; ``'raw'`` is rejected. A source registered
            with a kind other than ``counts`` is rejected. ``None`` picks the source registered as
            raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the
            only counts source (the object default from ``set_default_source`` chooses among
            several); it raises when there is none.
        groupby : default None
            ``obs`` column of group labels; validated (no missing/blank/boolean labels) and
            recorded. ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``,
            set by ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when
            none is recorded.
        min_cells_expressed : default 20
            Nonnegative integer; keep genes with counts > 0 in at least this many cells.
        min_mean_counts : default 0.1
            Nonnegative finite value; when positive, keep only genes whose mean count across cells
            is strictly greater.

        Returns
        -------
        AnnData (or ``sctidy_object``) subset to the kept genes, with the filter settings in
        ``uns['sctidy']['trajectory_input']``. Raises an error if no gene passes.

        Examples
        --------
        >>> obj = obj.build_trajectory_input(source='layer:counts', groupby='celltype')
        """
        from sctidy.trajectory.inputs import build_trajectory_input
        return build_trajectory_input(self, source=source, groupby=groupby,
                                      min_cells_expressed=min_cells_expressed,
                                      min_mean_counts=min_mean_counts)

    @single_threaded
    def prepare_trajectory_input(self, *, source=None, groupby=None, target_cells=None, fraction=None,
                               balance_samples=False, sample_column=None, random_seed=42,
                               min_cells_expressed=20, min_mean_counts=0.1, rng='numpy') -> 'sctidy_object':
        """Validates counts, optionally samples cells with ``downsample_cells``, then filters genes
        with ``build_trajectory_input``. With neither ``target_cells`` nor ``fraction`` all cells
        are kept (sampling mode ``'keep-all'``). With ``rng='r'`` and the R defaults
        (``random_seed=123``, ``target_cells=6000``) it reproduces the cell selection and gene
        filtering of R ``build_trajectory_input_from_seurat``.

        Method form of ``sctidy.trajectory.inputs.prepare_trajectory_input`` applied to this object.

        Parameters
        ----------
        source : default None
            Count matrix: ``'X'`` or ``'layer:<name>'``. ``None`` picks the source registered as
            raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the
            only counts source (the object default from ``set_default_source`` chooses among
            several); it raises when there is none.
        groupby : default None
            ``obs`` column of group labels used for stratified sampling. ``None`` uses the active
            identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        target_cells : default None
            Forwarded to ``downsample_cells``.
        fraction : default None
            Forwarded to ``downsample_cells``.
        balance_samples : default False
            Forwarded to ``downsample_cells``; requires ``target_cells``.
        sample_column : default None
            Forwarded to ``downsample_cells``.
        random_seed : default 42
            Forwarded to ``downsample_cells``.
        min_cells_expressed : default 20
            Forwarded to ``build_trajectory_input``.
        min_mean_counts : default 0.1
            Forwarded to ``build_trajectory_input``.
        rng : default 'numpy'
            Forwarded to ``downsample_cells``: ``'numpy'`` or ``'r'``.

        Returns
        -------
        AnnData (or ``sctidy_object``) with sampled cells and filtered genes, and
        ``uns['sctidy']['sampling']`` and ``uns['sctidy']['trajectory_input']`` records.

        Examples
        --------
        >>> obj = obj.prepare_trajectory_input(source='layer:counts', groupby='celltype', target_cells=3000, balance_samples=True, sample_column='sample')
        """
        from sctidy.trajectory.inputs import prepare_trajectory_input
        return prepare_trajectory_input(self, source=source, groupby=groupby,
            target_cells=target_cells, fraction=fraction, balance_samples=balance_samples,
            sample_column=sample_column, random_seed=random_seed,
            min_cells_expressed=min_cells_expressed, min_mean_counts=min_mean_counts, rng=rng)

    @single_threaded
    def run_paga(self, *, groupby=None, neighbors_key=None, key_added='trajectory_paga', inplace=False) -> 'sctidy_object':
        """Runs Scanpy ``tl.paga`` (model ``v1.2``, no RNA velocity) on an isolated copy of the
        neighbors graph and stores the undirected group connectivity. Returns a detached object by
        default; output keys must be new.

        Method form of ``sctidy.trajectory.paga.run_paga`` applied to this object.

        Parameters
        ----------
        groupby : default None
            ``obs`` column of group labels (nonblank strings or finite numbers, no missing values);
            at least two observed groups. Categories follow order of first appearance. ``None``
            uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
            ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none
            is recorded.
        neighbors_key : default None
            ``uns`` key of an existing neighbors graph (its ``params.n_neighbors`` must be a
            positive integer). ``None`` uses the one neighbors graph built by
            ``build_neighbors(route='scanpy')`` (``uns[<key>]`` with ``sctidy_kind``
            ``'neighbors'`` and both ``obsp`` graphs present) and raises when the object holds none
            or several; Seurat SNN graphs are not considered.
        key_added : default 'trajectory_paga'
            ``uns`` key for the result; nonblank, no slash/whitespace, not a reserved name
            (``pca``, ``neighbors``, ``umap``, ``log1p``, ``hvg``, ``sctidy``).
        inplace : default False
            Bool; commit into the input and return it, otherwise return a new object.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``uns[key_added]`` containing ``connectivities`` (CSR),
        optional ``connectivities_tree``, ``category_order``, ``params``, ``sctidy_kind``; the call
        is recorded under ``uns['sctidy']['trajectory']['run_paga']``.

        Examples
        --------
        >>> obj = obj.run_paga(groupby='celltype', neighbors_key='neighbors')
        """
        from sctidy.trajectory.paga import run_paga
        result = run_paga(self, groupby=groupby, neighbors_key=neighbors_key,
                          key_added=key_added, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def run_dpt(self, *, root_cell, neighbors_key=None, n_components=None, n_dcs=None,
               random_seed=None, key_added='trajectory_dpt', inplace=False) -> 'sctidy_object':
        """Runs Scanpy ``tl.diffmap`` and ``tl.dpt`` (no branchings) from an explicit root cell.
        Pseudotime is in [0, 1] within the root's connected graph component (at least three cells)
        and missing (NaN) elsewhere. Returns a detached object by default; rerooting reuses the saved map.

        Method form of ``sctidy.trajectory.paga.run_dpt`` applied to this object.

        Parameters
        ----------
        root_cell : required
            Barcode in ``obs_names`` used as the root.
        neighbors_key : default None
            ``uns`` key of an existing neighbors graph. ``None`` uses the one neighbors graph built
            by ``build_neighbors(route='scanpy')`` (``uns[<key>]`` with ``sctidy_kind``
            ``'neighbors'`` and both ``obsp`` graphs present) and raises when the object holds none
            or several; Seurat SNN graphs are not considered.
        n_components : default None
            Number of diffusion components (``None`` inherits the saved setting or uses 10);
            integer >= 3 and smaller than the number of cells.
        n_dcs : default None
            Number of diffusion components used by DPT (``None`` inherits the saved setting or uses
            10); integer with 3 <= ``n_dcs`` <= ``n_components``.
        random_seed : default None
            Integer in uint32 range passed to ``diffmap`` as ``random_state``. ``None`` inherits
            the saved seed or uses 42.
        key_added : default 'trajectory_dpt'
            Output namespace (same naming rules as in ``run_paga``). For a previous DPT result,
            reuse the stored diffusion map on the unchanged graph and replace pseudotime and root
            records. Omitted settings inherit stored values. Explicit ``n_dcs`` may change within
            the saved map. Use a fresh namespace for different fit settings, a changed graph or
            cell order, or incomplete or unverified results.
        inplace : default False
            Bool; commit into the input and return it, otherwise return a new object.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obs[f'{key_added}_pseudotime']`` (recorded as the
        default pseudotime column, ``uns['sctidy']['defaults']['pseudotime']``),
        ``obs[f'{key_added}_component']`` (graph component labels), ``obsm[f'X_{key_added}']``
        (diffusion coordinates) and ``uns[key_added]`` (``diffmap_evals``, ``root_cell``,
        ``root_index``, ``neighbors_key``, ``params``, cell counts, ``sctidy_kind``).

        Examples
        --------
        >>> obj = obj.run_dpt(root_cell='AAACCTGAGAAACCAT-1', neighbors_key='neighbors')
        """
        from sctidy.trajectory.paga import run_dpt
        result = run_dpt(self, root_cell=root_cell, neighbors_key=neighbors_key,
                         n_components=n_components, n_dcs=n_dcs,
                         random_seed=random_seed, key_added=key_added, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def select_pseudotime_composition_bins(self, *, pseudotime_column=None, groupby=None,
                                       sample_column=None, bin_candidates=None,
                                       min_cells_candidates=None, max_bins=40,
                                       auto_merge=True, group_order=None):
        """Evaluates every (seed bin count, minimum support) combination, then selects by score
        ascending, final segment count ascending, seed count descending, support ascending. Usable
        cells have finite pseudotime and a nonblank string group; cells are ordered by pseudotime
        then barcode. Each seed bin must meet the requested support before optimization. A zero
        pseudotime span or no feasible combination gives no recommendation (``binning=None``).
        Work-size limits (grid sizes, seed counts <= 256, DP work, cells x groups) raise an error
        when exceeded.

        Method form of ``sctidy.trajectory.pseudotime_composition.select_pseudotime_composition_bins`` applied to this object.

        Parameters
        ----------
        pseudotime_column : default None
            Real numeric (non-boolean) metadata column of pseudotime. ``None`` uses the pseudotime
            column recorded on an AnnData/``sctidy_object``
            (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``,
            ``run_slingshot``, ``order_monocle3_cells``/``run_monocle3_trajectory`` and
            ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column
            is gone; DataFrame input needs it explicitly.
        groupby : default None
            String or categorical metadata column of group labels (e.g. cell types). ``None`` uses
            the active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        sample_column : default None
            Optional metadata column of sample labels used only for the descriptive
            ``sample_support`` table; missing labels do not exclude cells.
        bin_candidates : default None
            Grid of positive integer seed bin counts (sorted, deduplicated, not clipped by
            ``max_bins``). ``None`` uses 10 through ``min(40, max_bins)`` (1 through that bound
            when it is below 10).
        min_cells_candidates : default None
            Grid of positive integer minimum cells per seed bin. ``None`` uses 10 through 40.
        max_bins : default 40
            Positive integer upper bound for the default seed grid.
        auto_merge : default True
            Bool; ``True`` merges seed bins by dynamic programming, ``False`` scores the unmerged
            seed partition.
        group_order : default None
            Unique nonblank group labels placed first in the level order; remaining observed labels
            follow lexically.

        Returns
        -------
        dict with ``cell_groups`` (all input rows with metadata and ``composition_bin``,
        ``composition_group_id``, ``composition_group_label``, ``composition_region_type``,
        ``composition_pt_min``, ``composition_pt_max``), ``bin_table``, ``composition_table``,
        ``boundary_table``, ``assignments``, ``sample_support``, ``candidate_table``, ``binning``
        (replayable specification or ``None``), ``selection``, ``configuration``, ``diagnostics``.

        Examples
        --------
        >>> bins = obj.select_pseudotime_composition_bins(pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype', sample_column='sample')
        """
        from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins
        return select_pseudotime_composition_bins(self, pseudotime_column=pseudotime_column,
            groupby=groupby, sample_column=sample_column, bin_candidates=bin_candidates,
            min_cells_candidates=min_cells_candidates, max_bins=max_bins,
            auto_merge=auto_merge, group_order=group_order)

    @single_threaded
    def compare_pseudotime_composition_bin_sensitivity(self, *, pseudotime_column=None, groupby=None,
                                                  sample_column=None, bin_candidates=None,
                                                  min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40,
                                                  auto_merge=True, group_order=None):
        """Mirrors R ``compare_monocle2_composition_bin_sensitivity``: runs
        ``select_pseudotime_composition_bins`` with ``min_cells_values`` as the support grid and
        returns R's named result. Tables keep the selector's Python column names.

        Method form of ``sctidy.trajectory.pseudotime_composition.compare_pseudotime_composition_bin_sensitivity`` applied to this object.

        Parameters
        ----------
        pseudotime_column : default None
            Numeric metadata column of pseudotime. ``None`` uses the pseudotime column recorded on
            an AnnData/``sctidy_object`` (``uns['sctidy']['defaults']['pseudotime']``, written by
            ``run_dpt``, ``run_slingshot``, ``order_monocle3_cells``/``run_monocle3_trajectory``
            and ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the
            column is gone; DataFrame input needs it explicitly.
        groupby : default None
            String or categorical metadata column of group labels. ``None`` uses the active
            identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        sample_column : default None
            Optional sample-label column (descriptive support only).
        bin_candidates : default None
            Seed bin count grid, as in ``select_pseudotime_composition_bins``.
        min_cells_values : default (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40)
            Positive integer support values (a scalar is accepted) passed as
            ``min_cells_candidates``.
        max_bins : default 40
            Upper bound for the default seed grid.
        auto_merge : default True
            Bool; merge seed bins by dynamic programming.
        group_order : default None
            Labels placed first in the group level order.

        Returns
        -------
        dict with ``resolution_summary`` (candidate table), ``breakpoint_table`` (bin table, empty
        without a recommendation), ``type_location_summary`` (composition table, likewise),
        ``selector_result`` (full selector dict), ``status``, ``recommendation_available``,
        ``diagnostics``, ``interpretation``.

        Examples
        --------
        >>> sensitivity = obj.compare_pseudotime_composition_bin_sensitivity(pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype', min_cells_values=(10, 20, 30))
        """
        from sctidy.trajectory.pseudotime_composition import compare_pseudotime_composition_bin_sensitivity
        return compare_pseudotime_composition_bin_sensitivity(self,
            pseudotime_column=pseudotime_column, groupby=groupby, sample_column=sample_column,
            bin_candidates=bin_candidates, min_cells_values=min_cells_values, max_bins=max_bins,
            auto_merge=auto_merge, group_order=group_order)

    @single_threaded
    def apply_pseudotime_composition_bins(self, *, binning, pseudotime_column=None, groupby=None,
                                      sample_column=None, group_order=None):
        """Replays a stored ``binning`` specification after validating its version, source cell
        IDs/pseudotime/groups (including excluded rows), ``auto_merge`` mode, recomputed cuts,
        initial support and assignments. Row reordering is allowed; any change in source identity
        or an inconsistent specification raises an error. Does not modify the input.

        Method form of ``sctidy.trajectory.pseudotime_composition.apply_pseudotime_composition_bins`` applied to this object.

        Parameters
        ----------
        binning : required
            Specification dict from a selector result (``result['binning']``).
        pseudotime_column : default None
            Metadata column of pseudotime (must match the stored source identity). ``None`` uses
            the pseudotime column recorded on an AnnData/``sctidy_object``
            (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``,
            ``run_slingshot``, ``order_monocle3_cells``/``run_monocle3_trajectory`` and
            ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column
            is gone; DataFrame input needs it explicitly.
        groupby : default None
            Metadata column of group labels (must match the stored source identity). ``None`` uses
            the active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        sample_column : default None
            Optional sample-label column for the descriptive ``sample_support`` table.
        group_order : default None
            Group order; ``None`` uses the stored order. The resulting level order must equal the
            stored one.

        Returns
        -------
        dict with ``cell_groups``, ``bin_table``, ``composition_table``, ``boundary_table``,
        ``assignments``, ``sample_support``, ``binning``, ``diagnostics``.

        Examples
        --------
        >>> bins = obj.select_pseudotime_composition_bins(pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype')
        >>> applied = obj.apply_pseudotime_composition_bins(binning=bins['binning'], pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype')
        """
        from sctidy.trajectory.pseudotime_composition import apply_pseudotime_composition_bins
        return apply_pseudotime_composition_bins(self, binning=binning,
            pseudotime_column=pseudotime_column, groupby=groupby,
            sample_column=sample_column, group_order=group_order)

    @single_threaded
    def stratify_pseudotime_composition_bins(self, *, pseudotime_column=None, groupby=None, strata_columns,
                                              sample_column=None, bin_candidates=None,
                                              min_cells_candidates=None, max_bins=40,
                                              auto_merge=True, group_order=None):
        """Runs the composition selector separately within each observed combination of
        ``strata_columns`` (e.g. trajectory branch and condition); cells with a missing stratum
        label are excluded. Per-stratum specifications in ``binning`` replay with
        ``apply_pseudotime_composition_bins`` on the stratum subset. The input is not modified.

        Method form of ``sctidy.trajectory.pseudotime_composition.stratify_pseudotime_composition_bins`` applied to this object.

        Parameters
        ----------
        pseudotime_column : default None
            Real numeric (non-boolean) metadata column of pseudotime. ``None`` uses the pseudotime
            column recorded on an AnnData/``sctidy_object``
            (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``,
            ``run_slingshot``, ``order_monocle3_cells``/``run_monocle3_trajectory`` and
            ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column
            is gone; DataFrame input needs it explicitly.
        groupby : default None
            String or categorical metadata column of group labels (e.g. cell types). ``None`` uses
            the active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        strata_columns : required
            Nonempty sequence of unique metadata column names of string or categorical labels; each
            observed label combination is one stratum. Columns must differ from
            ``pseudotime_column``, ``groupby`` and ``sample_column``.
        sample_column : default None
            Optional metadata column of sample labels used only for each stratum's descriptive
            ``sample_support`` table; missing labels do not exclude cells.
        bin_candidates : default None
            Grid of positive integer seed bin counts passed to each stratum selector (sorted,
            deduplicated, not clipped by ``max_bins``). ``None`` uses 10 through ``min(40,
            max_bins)`` (1 through that bound when it is below 10).
        min_cells_candidates : default None
            Grid of positive integer minimum cells per seed bin passed to each stratum selector.
            ``None`` uses 10 through 40.
        max_bins : default 40
            Positive integer upper bound for the default seed grid.
        auto_merge : default True
            Bool; ``True`` merges seed bins by dynamic programming, ``False`` scores the unmerged
            seed partition.
        group_order : default None
            Unique nonblank group labels placed first in the level order in every stratum;
            remaining observed labels follow lexically.

        Returns
        -------
        dict with ``strata`` (one row per stratum: ``stratum_id``, the stratum columns, cell
        counts, selector status, selected counts and score), ``results`` (``{stratum_id: selector
        result}``, ``None`` for a stratum without usable cells), ``bin_table``,
        ``composition_table``, ``boundary_table``, ``assignments``, ``sample_support`` and
        ``candidate_table`` (the selector tables concatenated with leading ``stratum_id`` and
        stratum columns), ``cell_groups`` (all input rows with the composition columns and
        ``composition_stratum_id``), ``binning`` (``{stratum_id: specification or None}``),
        ``configuration`` and ``diagnostics``.

        Examples
        --------
        >>> stratified = obj.stratify_pseudotime_composition_bins(pseudotime_column='trajectory_dpt_pseudotime', groupby='celltype', strata_columns=['branch', 'condition'], sample_column='sample')
        """
        from sctidy.trajectory.pseudotime_composition import stratify_pseudotime_composition_bins
        return stratify_pseudotime_composition_bins(self, pseudotime_column=pseudotime_column,
            groupby=groupby, strata_columns=strata_columns, sample_column=sample_column,
            bin_candidates=bin_candidates, min_cells_candidates=min_cells_candidates,
            max_bins=max_bins, auto_merge=auto_merge, group_order=group_order)

    @single_threaded
    def compare_pseudotime_composition_conditions(self, *, pseudotime_column=None, groupby=None,
                                                  condition_column, sample_column=None,
                                                  branch_column=None, binning=None,
                                                  bin_candidates=None, min_cells_candidates=None,
                                                  max_bins=40, auto_merge=True, group_order=None,
                                                  n_permutations=1000, random_seed=0):
        """Selects regions per branch, compares the ``groupby`` composition across conditions with
        a sample-level permutation test (condition labels permuted among samples; statistic
        ``0.5 * sum_c sum_g |p_cg - p_g|``), and reports per-condition breakpoint shifts. The
        input is not modified and no file is written.

        Method form of ``sctidy.trajectory.pseudotime_composition.compare_pseudotime_composition_conditions`` applied to this object.

        Parameters
        ----------
        pseudotime_column : default None
            Real numeric (non-boolean) metadata column of pseudotime. ``None`` uses the pseudotime
            column recorded on an AnnData/``sctidy_object``
            (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``,
            ``run_slingshot``, ``order_monocle3_cells``/``run_monocle3_trajectory`` and
            ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column
            is gone; DataFrame input needs it explicitly.
        groupby : default None
            String or categorical metadata column of group labels (e.g. cell types or branches).
            ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
            ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none
            is recorded.
        condition_column : required
            String or categorical metadata column of experimental condition labels; cells with a
            missing or blank label are excluded from the comparison.
        sample_column : default None
            Metadata column of sample labels (the permutation unit). Samples in analyzed strata
            must have nonmissing labels and each sample must map to a single condition. ``None``
            uses the default sample column (``uns['sctidy']['defaults']['sample']``, set by
            ``set_default_sample`` or on reading), else the only one of ``sample_id``, ``sample``,
            ``orig.ident``, ``orig_ident`` in ``obs``; it raises when there is none or several.
        branch_column : default None
            Optional string or categorical metadata column of trajectory branch labels; regions are
            selected per branch and condition comparisons are made within each branch. ``None``
            treats all cells as one stratum.
        binning : default None
            ``None`` selects regions; a single specification (from a selector result) when
            ``branch_column`` is ``None``, or a ``{branch_label: specification}`` mapping when
            ``branch_column`` is given (a branch without an entry is selected automatically).
            Cannot be combined with ``bin_candidates`` or ``min_cells_candidates``.
        bin_candidates : default None
            Grid of positive integer seed bin counts passed to each selector call. ``None`` uses 10
            through ``min(40, max_bins)`` (1 through that bound when it is below 10).
        min_cells_candidates : default None
            Grid of positive integer minimum cells per seed bin. ``None`` uses 10 through 40.
        max_bins : default 40
            Positive integer upper bound for the default seed grid.
        auto_merge : default True
            Bool; ``True`` merges seed bins by dynamic programming, ``False`` scores the unmerged
            seed partition.
        group_order : default None
            Unique nonblank group labels placed first in the level order.
        n_permutations : default 1000
            Positive integer number of sample-level condition permutations (at most 100000).
        random_seed : default 0
            Nonnegative integer seed for the local NumPy generator; caller RNG state is not used or
            modified.

        Returns
        -------
        dict with ``strata`` (one row per branch stratum with the pooled selector status),
        ``results`` (``{stratum_id: pooled selector or replay result}``), ``bin_table``,
        ``composition_table``, ``boundary_table``, ``assignments``, ``sample_support``,
        ``candidate_table``, ``binning`` (``{stratum_id: specification or None}``),
        ``condition_segmentation`` (per branch and condition selector status),
        ``condition_boundary_table`` (per-condition breakpoints with ``breakpoint_shift`` against
        the pooled breakpoint of the same ``boundary_id``), ``condition_composition_table`` (region
        composition by condition), ``condition_group_shift_table`` (per-group proportions and
        differences), ``condition_test_table`` (permutation statistic, ``p_value``,
        Benjamini-Hochberg ``q_value``), ``cell_groups`` (all input rows with composition columns
        and ``composition_stratum_id``), ``configuration``, ``diagnostics``, ``status`` and
        ``recommendation_available``.

        Examples
        --------
        >>> compared = obj.compare_pseudotime_composition_conditions(pseudotime_column='trajectory_dpt_pseudotime', groupby='branch', condition_column='condition', sample_column='sample', branch_column='State')
        """
        from sctidy.trajectory.pseudotime_composition import compare_pseudotime_composition_conditions
        return compare_pseudotime_composition_conditions(self, pseudotime_column=pseudotime_column,
            groupby=groupby, condition_column=condition_column, sample_column=sample_column,
            branch_column=branch_column, binning=binning, bin_candidates=bin_candidates,
            min_cells_candidates=min_cells_candidates, max_bins=max_bins, auto_merge=auto_merge,
            group_order=group_order, n_permutations=n_permutations, random_seed=random_seed)

    @single_threaded
    def calculate_gene_score_correlation(self, gene_vec1, gene_vec2, *, score_names=('score1', 'score2'),
                                       source='X', groupby=None, sample_column=None,
                                       correlation_method='spearman', max_rank=1500,
                                       facet_column=None):
        """Scores two unsigned gene sets once with ``add_ucell_score`` (``missing_genes='skip'``,
        ``ties_method='average'``) and passes the scores to ``correlate_gene_scores``. Missing
        genes are excluded with a warning; overlapping genes are reported and warned. The input is
        not modified.

        Method form of ``sctidy.stats.gene_score_correlation.calculate_gene_score_correlation`` applied to this object.

        Parameters
        ----------
        gene_vec1 : required
            Non-empty sequence of unsigned gene IDs for the first score (duplicates removed).
        gene_vec2 : required
            Non-empty sequence of unsigned gene IDs for the second score.
        score_names : default ('score1', 'score2')
            Names of the two score columns.
        source : default 'X'
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` expression used for UCell (needs at least two
            genes).
        groupby : default None
            Passed to ``correlate_gene_scores``.
        sample_column : default None
            Passed to ``correlate_gene_scores``.
        correlation_method : default 'spearman'
            ``'spearman'`` or ``'pearson'``.
        max_rank : default 1500
            Positive integer UCell maximum rank; capped at the number of source genes.
        facet_column : default None
            Passed to ``correlate_gene_scores``.

        Returns
        -------
        ``sctidy_plot_dict`` as from ``correlate_gene_scores``, plus ``'gene_sets'``
        (``requested``, ``used``, ``missing``, ``overlap``); ``'parameters'`` also records source
        and ranks. Drawn with ``.plot_gene_score_correlation()``.

        Examples
        --------
        >>> corr = obj.calculate_gene_score_correlation(['CD3E', 'CD3D', 'CD2'], ['GZMB', 'PRF1', 'NKG7'], score_names=('t_cell', 'cytotoxic'), source='layer:lognorm', groupby='celltype')
        """
        from sctidy.stats.gene_score_correlation import calculate_gene_score_correlation
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        return make_plot_data(calculate_gene_score_correlation(
            self, gene_vec1, gene_vec2, score_names=score_names, source=source, groupby=groupby,
            sample_column=sample_column, correlation_method=correlation_method,
            max_rank=max_rank, facet_column=facet_column), 'calculate_gene_score_correlation')

    # ---- object-function methods (forward to the module functions) ----
    @single_threaded
    def find_conserved_markers(self, *, source=None, groupby=None, group, grouping_column, reference=None, test='wilcox', features=None, logfc_threshold=0.1, min_pct=0.01, min_diff_pct=float('-inf'), only_pos=False, max_cells_per_ident=None, random_seed=1, min_cells_group=3, pseudocount=1.0, base=2.0, gene_symbol_column=None):
        """FindConservedMarkers port; see ``find_conserved_markers``.

        Method form of ``sctidy.annotation.markers.find_conserved_markers`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p values on the main feature
            axis. ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        groupby : default None
            ``obs`` column holding the identity labels; missing values rejected. ``None`` uses the
            active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        group : required
            One label or a list of distinct labels of ``groupby`` forming the tested side.
        grouping_column : required
            ``obs`` column whose levels are tested separately (must differ from ``groupby``;
            missing values rejected).
        reference : default None
            Label(s) of the comparison side; ``None`` uses all other cells of the level. Must not
            share labels with ``group``.
        test : default 'wilcox'
            ``'wilcox'``, ``'t'`` or ``'LR'``, as in ``find_all_markers``.
        features : default None
            Restrict testing to these source feature IDs.
        logfc_threshold : default 0.1
            Pre-test fold-change filter.
        min_pct : default 0.01
            Pre-test minimum detection rate (max of the two sides).
        min_diff_pct : default -np.inf
            Pre-test minimum detection-rate difference.
        only_pos : default False
            Keep only positive fold changes.
        max_cells_per_ident : default None
            Downsample each side before the test (R ``set.seed``/``sample`` port).
        random_seed : default 1
            Seed for downsampling.
        min_cells_group : default 3
            Levels with fewer ``group`` cells are skipped with a warning; a reference side below
            this raises ``ValueError``.
        pseudocount : default 1.0
            Pseudocount in the fold-change calculation.
        base : default 2.0
            Logarithm base of the fold change (sets the fold-change column name).
        gene_symbol_column : default None
            Optional ``var`` column appended as ``gene_symbol``.

        Returns
        -------
        ``pandas.DataFrame`` with ``gene_id``, per tested level ``L`` the columns ``L_p_value,
        L_avg_log2_fc, L_pct_1, L_pct_2, L_adjusted_p_value``, and, when at least two levels were
        tested, ``max_p_value`` and ``minimump_p_value`` (rows ordered by it); ``attrs`` record
        tested and skipped levels. When the object records a species
        (``uns['sctidy']['species']``), the table carries it in ``attrs['species']``, which
        ``run_overrepresentation_analysis`` reads.

        Examples
        --------
        >>> conserved = obj.find_conserved_markers(source='layer:lognorm', groupby='celltype', group='T cells', grouping_column='condition', only_pos=True)
        """
        from sctidy.annotation.markers import find_conserved_markers
        return find_conserved_markers(self, source=source, groupby=groupby, group=group, grouping_column=grouping_column, reference=reference, test=test, features=features, logfc_threshold=logfc_threshold, min_pct=min_pct, min_diff_pct=min_diff_pct, only_pos=only_pos, max_cells_per_ident=max_cells_per_ident, random_seed=random_seed, min_cells_group=min_cells_group, pseudocount=pseudocount, base=base, gene_symbol_column=gene_symbol_column)

    @single_threaded
    def score_markers(self, *, source=None, groupby=None, features=None):
        """Score marker genes per group; see ``score_markers``.

        Method form of ``sctidy.annotation.markers.score_markers`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p values on the main feature
            axis. ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        groupby : default None
            ``obs`` column with the groups (categorical order or sorted labels). ``None`` uses the
            active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        features : default None
            Restrict to these source feature IDs (scran ``subset.row``; ranks are computed within
            it).

        Returns
        -------
        ``dict`` ``{group: DataFrame}`` indexed by ``gene_id``, with scran columns in scran order;
        scran ``self.average``/``logFC.cohen``/``AUC``/``logFC.detected`` are written
        ``self_average``/``log_fc_cohen``/``auc``/``log_fc_detected`` (e.g. ``mean_log_fc_cohen``,
        ``rank_auc``). When the object records a species (``uns['sctidy']['species']``), each table
        carries it in ``attrs['species']``, which ``run_overrepresentation_analysis`` reads.

        Examples
        --------
        >>> marker_scores = obj.score_markers(source='layer:lognorm', groupby='celltype')
        """
        from sctidy.annotation.markers import score_markers
        return score_markers(self, source=source, groupby=groupby, features=features)

    @single_threaded
    def summarize_marker_consistency(self, *, source=None, groupby=None, sample_column=None, markers, min_cells=3, leave_one_out=False):
        """Summarize marker consistency across samples; see ``summarize_marker_consistency``.

        Method form of ``sctidy.annotation.markers.summarize_marker_consistency`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p values on the main feature
            axis; detection is a non-zero value. ``None`` picks the one source registered as
            natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none.
        groupby : default None
            ``obs`` column with the cluster labels used in ``markers``. ``None`` uses the active
            identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        sample_column : default None
            ``obs`` column with sample IDs. ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; it raises when there is none or several.
        markers : required
            DataFrame with ``cluster`` and ``gene_id`` columns (e.g. ``find_all_markers`` output);
            other columns are ignored.
        min_cells : default 3
            Minimum target and background cells within a sample for it to be eligible; otherwise
            the difference is NA.
        leave_one_out : default False
            Omit each value of ``sample_column`` in turn. Average target minus background detection
            fractions equally across eligible units for each fixed marker pair. Use donor IDs for
            donor sensitivity.

        Returns
        -------
        ``dict`` with ``'detail'`` (per cluster, gene and sample: ``n_target``, ``n_background``,
        ``eligible``, ``pct_difference``) and ``'summary'`` (per cluster and gene:
        ``eligible_samples``, ``positive_samples``, ``negative_samples``, ``neutral_samples``,
        ``direction_consistency``, ``sample_coverage``). With ``leave_one_out=True``,
        ``leave_one_out`` holds the full and reduced means, change, eligible counts, status and a
        nullable sign reversal flag per pair and omitted unit. When the object records a species,
        ``detail`` and ``summary`` carry it in ``attrs['species']``.

        Examples
        --------
        >>> consistency = obj.summarize_marker_consistency(source='layer:lognorm', groupby='seurat_louvain_res_0_5', sample_column='sample', markers=markers)
        """
        from sctidy.annotation.markers import summarize_marker_consistency
        return summarize_marker_consistency(self, source=source, groupby=groupby, sample_column=sample_column, markers=markers, min_cells=min_cells, leave_one_out=leave_one_out)

    @single_threaded
    def evaluate_reference_mapping(self, *, donor_column, label_column, genes, source=None, expression_scale=None, n_components, k, random_seed, max_dense_bytes, train_donors, calibration_donors, evaluation_donors, thresholds, max_empirical_error, withheld_label=None, batch_size=256):
        """Conformal evaluation of reference label mapping; see ``evaluate_reference_mapping``.

        Method form of ``sctidy.annotation.reference_mapping_validation.evaluate_reference_mapping`` applied to this object.

        Parameters
        ----------
        donor_column : required
            ``obs`` column with donor IDs (no NA).
        label_column : required
            ``obs`` column with truth labels (no NA); distinct from ``donor_column``.
        genes : required
            Non-empty gene IDs used for the reference PCA.
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative values. ``None`` picks
            the one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        expression_scale : default None
            Must be ``'log_normalized'``. ``None`` is read from the registered kind of the resolved
            ``source``: ``'log_normalized'`` for a source registered as natural-log1p normalized; a
            source registered as raw counts, with another kind or not registered raises and asks
            for an explicit value (no normalization is performed).
        n_components : required
            Number of PCA components (at most ``min(n_train - 1, n_genes)``).
        k : required
            Number of voting neighbours.
        random_seed : required
            Integer in [0, 2**32 - 1] passed to the PCA fit.
        max_dense_bytes : required
            Working-array budget checked before slicing for the fit and every query donor.
        train_donors : required
            Donors used to fit the reference.
        calibration_donors : required
            Donors used to select the threshold rule.
        evaluation_donors : required
            Donors assessed with the selected rule; each is one fold. The three partitions must be
            disjoint and cover all observed donors exactly.
        thresholds : required
            Non-empty ordered list of dicts with exactly ``min_support`` (None or [0, 1]) and
            ``max_distance`` (None or non-negative).
        max_empirical_error : required
            Required maximum pooled calibration error in [0, 1].
        withheld_label : default None
            Optional label removed from training only and marked unknown in calibration and
            evaluation (leave-one-type-out); must occur in all three partitions.
        batch_size : default 256
            Query cells projected per batch.

        Returns
        -------
        ``dict`` with ``'predictions'`` (evaluation table), ``'calibration_predictions'``,
        ``'rule'``, ``'threshold_family'``, ``'folds'``, ``'shifts'``, ``'per_donor'``,
        ``'per_class'``, ``'confusion'``, ``'macro_donor'`` (empty if no rule is feasible) and
        ``'params'``.

        Examples
        --------
        >>> evaluation = obj.evaluate_reference_mapping(donor_column='sample', label_column='celltype', genes=list(adata.var_names[adata.var['highly_variable']]), source='layer:lognorm', expression_scale='log_normalized', n_components=20, k=15, random_seed=0, max_dense_bytes=2 ** 28, train_donors=['D1', 'D2', 'D3'], calibration_donors=['D4'], evaluation_donors=['D5', 'D6'], thresholds=[{'min_support': None, 'max_distance': None}, {'min_support': 0.6, 'max_distance': None}], max_empirical_error=0.05)
        """
        from sctidy.annotation.reference_mapping_validation import evaluate_reference_mapping
        return evaluate_reference_mapping(self, donor_column=donor_column, label_column=label_column, genes=genes, source=source, expression_scale=expression_scale, n_components=n_components, k=k, random_seed=random_seed, max_dense_bytes=max_dense_bytes, train_donors=train_donors, calibration_donors=calibration_donors, evaluation_donors=evaluation_donors, thresholds=thresholds, max_empirical_error=max_empirical_error, withheld_label=withheld_label, batch_size=batch_size)

    @single_threaded
    def infer_cellchat_communication(self, *, source=None, groupby=None, species=None, resource, n_boot=100, random_seed=1, aggregator='triMean', kh=0.5, hill_n=1, threshold=0.05, max_memory_bytes=512 * 1024 ** 2, population_size=True, min_cells_per_group=None):
        """CellChat communication probabilities; see ``infer_cellchat_communication``.

        Method form of ``sctidy.communication.cellchat.infer_cellchat_communication`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression matrix to use: ``'X'``, ``'raw'`` or ``'layer:<key>'``. It must be
            registered with kind ``normalized`` or ``log1p_normalized``, and its values must be
            finite and nonnegative. All resource genes must be present. ``None`` picks the one
            source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        groupby : default None
            ``obs`` column with the cell-group labels. Labels must be nonmissing, nonblank strings,
            and there must be at least 2 groups. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        species : default None
            ``'human'`` or ``'mouse'``. ``None`` uses the species recorded on the object (or its
            Ensembl gene IDs) and raises when it is unknown.
        resource : required
            Ligand-receptor resource table, checked with ``validate_resource``.
        n_boot : default 100
            Positive integer number of label permutations.
        random_seed : default 1
            Nonnegative integer seed for NumPy ``default_rng``. It does not reproduce R's
            permutations.
        aggregator : default 'triMean'
            Group-average method: ``'triMean'`` (quartiles weighted 1:2:1) or ``'mean'``.
        kh : default 0.5
            Positive Hill constant.
        hill_n : default 1
            Positive Hill coefficient.
        threshold : default 0.05
            P-value threshold in [0, 1]. ``significant`` and the network use ``pvalue <
            threshold``; pathway aggregation uses ``pvalue <= threshold``.
        max_memory_bytes : default 512 * 1024 ** 2
            Positive integer budget in bytes for planned allocations. Exceeding it raises
            ``MemoryError``. This is a conservative check, not an RSS limit.
        population_size : default True
            Strict bool. ``True`` (the default of the reference script ``run_cellchat.R``;
            CellChat's own ``computeCommunProb(population.size=)`` default is ``FALSE``) multiplies
            scores by the source and target cell fractions; ``False`` leaves them unweighted.
        min_cells_per_group : default None
            ``None`` or a positive integer. Groups whose ``n_cells`` is less than or equal to this
            value get probability 0.

        Returns
        -------
        ``sctidy_plot_dict`` (see ``sctidy.core.plot_data``; draw with
        ``.plot_cellchat_communication_dotplot()``) with keys ``interactions`` (one row per source,
        target and interaction: ``interaction_id``, ``source``, ``target``, ``pathway_name``,
        ``prob``, ``p_value``, ``significant``), ``pathways`` (summed ``prob`` of interactions with
        ``p_value <= threshold`` per source, target and pathway, full grid with zeros), ``network``
        (``count`` and summed ``prob`` ``weight`` of significant interactions per source-target
        pair, full grid), ``group_sizes`` (``group``, ``n_cells``) and ``provenance`` (CellChat
        source commit and the call parameters).

        Examples
        --------
        >>> cellchat_res = obj.infer_cellchat_communication(source='layer:lognorm', groupby='celltype', species='human', resource=lr_resource, n_boot=100)
        """
        from sctidy.communication.cellchat import infer_cellchat_communication
        return infer_cellchat_communication(self, source=source, groupby=groupby, species=species, resource=resource, n_boot=n_boot, random_seed=random_seed, aggregator=aggregator, kh=kh, hill_n=hill_n, threshold=threshold, max_memory_bytes=max_memory_bytes, population_size=population_size, min_cells_per_group=min_cells_per_group)

    @single_threaded
    def infer_cellchat_native(self, *, selection, source=None, groupby=None, species=None, **kwargs):
        """Native CellChat inference from a prepared selection; see ``infer_cellchat_native``.

        Method form of ``sctidy.communication.cellchat.infer_cellchat_native`` applied to this object.

        Parameters
        ----------
        selection : required
            Dict returned by ``select_cellchat_resource``, containing the database tables and
            metadata, provenance, ``signaling_genes`` and ``selected_interactions``. Its cell
            labels and signaling axis must match ``data``; otherwise rerun the selection.
        source : default None
            Expression matrix (``'X'``, ``'raw'`` or ``'layer:<key>'``). ``None`` uses the source
            recorded in the selection (``selection['provenance']['source']``); an explicit source
            must match it.
        groupby : default None
            ``obs`` column with the cell-group labels. It must match the selection's ``groupby``.
            ``None`` uses the selection's grouping (``selection['provenance']['groupby']``); an
            explicit value must match it.
        species : default None
            ``'human'`` or ``'mouse'``, and it must match the database species. ``None`` uses the
            species recorded on the object (or its Ensembl gene IDs) and raises when it is unknown.
        **kwargs
            Forwarded to ``infer_cellchat_communication``, for example ``n_boot``, ``random_seed``,
            ``threshold`` or ``max_memory_bytes``. ``max_memory_bytes`` (default ``512 * 1024 **
            2``) also bounds the native bridge.

        Returns
        -------
        ``dict`` with the same keys as ``infer_cellchat_communication`` (``interactions``,
        ``pathways``, ``network``, ``group_sizes``, ``provenance``). Extra provenance entries
        describe the native selection.

        Examples
        --------
        >>> cellchat_res = obj.infer_cellchat_native(selection=cellchat_selection, source='layer:lognorm', groupby='celltype', species='human', n_boot=100)
        """
        from sctidy.communication.cellchat import infer_cellchat_native
        return infer_cellchat_native(self, selection=selection, source=source, groupby=groupby, species=species, **kwargs)

    @single_threaded
    def run_cellphonedb_statistical(self, *, source=None, groupby=None, species=None, counts_data, database_zip, n_permutations=1000, threshold=0.1, p_value_cutoff=0.05, n_jobs=1, random_seed=42, max_memory_bytes=None):
        """CellPhoneDB statistical analysis; see ``run_cellphonedb_statistical``.

        Method form of ``sctidy.communication.cellphonedb.run_cellphonedb_statistical`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression matrix: ``'X'``, ``'raw'`` or ``'layer:<key>'``. It must be registered in
            ``uns['sctidy']['sources']`` with kind ``log1p_normalized``. Values must be real,
            finite, nonnegative and not all zero. ``None`` picks the one source registered as
            natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none.
        groupby : default None
            ``obs`` column with the cell-group labels. Labels must be nonblank strings, and there
            must be at least 2 groups. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        species : default None
            Only ``'human'`` is supported; ``'mouse'`` raises. ``None`` uses the species recorded
            on the object (or its Ensembl gene IDs) and raises when it is unknown.
        counts_data : required
            Gene-ID type used for exact matching against the database ``gene_table``:
            ``'ensembl'``, ``'gene_name'`` or ``'hgnc_symbol'``. Zero matches raise.
        database_zip : required
            Path to an existing local CellPhoneDB database ZIP. It is read only and never
            downloaded.
        n_permutations : default 1000
            Positive integer number of label permutations. With ``n_jobs=1`` it must be at least
            51, to keep the CellPhoneDB 5.0.1 contract.
        threshold : default 0.1
            Minimum fraction of cells in a group that must express each partner, in [0, 1].
        p_value_cutoff : default 0.05
            P-value cutoff in (0, 1] used to build ``significant_means``.
        n_jobs : default 1
            Only ``1`` is supported.
        random_seed : default 42
            Integer seed in [0, 2**32 - 1] used for the permutations. The global NumPy RNG state is
            restored afterwards.
        max_memory_bytes : default None
            Optional positive integer budget in bytes. It is compared against a lower bound of
            ``cells × genes × max(itemsize, 4)`` bytes for one dense matrix, and exceeding it
            raises ``MemoryError``. This is not a peak-RSS limit. ``None`` means no check.

        Returns
        -------
        ``dict`` with every native table returned by the backend, such as ``means``, ``pvalues``,
        ``significant_means``, ``deconvoluted``, ``deconvoluted_percents`` and the two
        ``CellSign_*`` keys. It also contains four support tables: ``group_sizes``, ``id_mapping``,
        ``gene_coverage`` and ``provenance``.

        Examples
        --------
        >>> cpdb_res = obj.run_cellphonedb_statistical(source='layer:lognorm', groupby='celltype', counts_data='hgnc_symbol', database_zip='cellphonedb.zip', n_permutations=1000)
        """
        from sctidy.communication.cellphonedb import run_cellphonedb_statistical
        return run_cellphonedb_statistical(self, source=source, groupby=groupby, species=species, counts_data=counts_data, database_zip=database_zip, n_permutations=n_permutations, threshold=threshold, p_value_cutoff=p_value_cutoff, n_jobs=n_jobs, random_seed=random_seed, max_memory_bytes=max_memory_bytes)

    @single_threaded
    def get_expressed_genes(self, *, source=None, groupby=None, cell_type, pct=0.1):
        """Genes expressed in a cell type above a detection fraction; see ``get_expressed_genes``.

        Method form of ``sctidy.communication.nichenet.get_expressed_genes`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression source (``'X'``, ``'raw'`` or ``'layer:<key>'``) registered as
            ``kind='log1p_normalized'`` in ``uns['sctidy']['sources']``. ``None`` picks the one
            source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        groupby : default None
            ``obs`` column with cell types (no missing labels). ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        cell_type : required
            Cell type label or list of labels present in ``groupby``.
        pct : default 0.1
            Minimum detection fraction in ``[0, 1]``.

        Returns
        -------
        ``list`` of gene names in source order.

        Examples
        --------
        >>> receiver_genes = obj.get_expressed_genes(source='layer:lognorm', groupby='celltype', cell_type='Monocyte', pct=0.1)
        """
        from sctidy.communication.nichenet import get_expressed_genes
        return get_expressed_genes(self, source=source, groupby=groupby, cell_type=cell_type, pct=pct)

    @single_threaded
    def generate_info_tables(self, *, source=None, groupby=None, senders_oi, receivers_oi, lr_network_filtered, condition_column=None, condition_oi=None, condition_reference=None, scenario='case_control'):
        """NicheNet sender/receiver information tables; see ``generate_info_tables``.

        Method form of ``sctidy.communication.nichenet.generate_info_tables`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression source registered as ``kind='log1p_normalized'``. ``None`` picks the one
            source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        groupby : default None
            ``obs`` column with cell types. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        senders_oi : required
            Sender cell type label(s) present in ``groupby``.
        receivers_oi : required
            Receiver cell type label(s) present in ``groupby``.
        lr_network_filtered : required
            Ligand-receptor ``pandas.DataFrame`` (``from``/``to`` or ``ligand``/``receptor``); all
            its genes must exist in the source.
        condition_column : default None
            ``obs`` condition column; the three condition arguments must be all ``None`` or all
            given.
        condition_oi : default None
            Condition label(s) of interest.
        condition_reference : default None
            Reference condition label(s).
        scenario : default 'case_control'
            ``'case_control'`` (requires the condition arguments) or ``'one_condition'`` (no
            condition DE).

        Returns
        -------
        ``dict`` with keys ``sender_receiver_de``, ``sender_receiver_info`` and ``lr_condition_de``
        (``None`` for ``'one_condition'``), each a ``pandas.DataFrame`` from
        ``process_table_to_ic``.

        Examples
        --------
        >>> info = obj.generate_info_tables(source='layer:lognorm', groupby='celltype', senders_oi=['T cell', 'NK cell'], receivers_oi='Monocyte', lr_network_filtered=lr_network_filtered, condition_column='condition', condition_oi='treated', condition_reference='control')
        """
        from sctidy.communication.nichenet import generate_info_tables
        return generate_info_tables(self, source=source, groupby=groupby, senders_oi=senders_oi, receivers_oi=receivers_oi, lr_network_filtered=lr_network_filtered, condition_column=condition_column, condition_oi=condition_oi, condition_reference=condition_reference, scenario=scenario)

    @single_threaded
    def convert_gene_ids_to_symbol(self, *, species=None, gene_column=None, from_type='auto', ambiguous='keep', db_path=None, inplace=False, reference_policy='error', gene_symbol_column=None):
        """Rename feature IDs to gene symbols offline; see ``convert_gene_ids_to_symbol``.

        Method form of ``sctidy.core.gene_annotation_db.convert_gene_ids_to_symbol`` applied to this object.

        Parameters
        ----------
        species : default None
            Species of the input IDs, ``'human'`` or ``'mouse'``. ``None`` uses the species
            recorded on the object (for a DataFrame, its ``attrs['species']``), else the Ensembl
            gene-ID prefixes (``ENSG`` human, ``ENSMUSG`` mouse), and raises when neither gives it
            (e.g. a DataFrame of symbols).
        gene_column : default None
            DataFrame only: column name or zero-based position holding the IDs; ``None`` uses the
            index.
        from_type : default 'auto'
            ``'auto'``, ``'ENSEMBL'``, ``'ENTREZID'`` or ``'SYMBOL'``.
        ambiguous : default 'keep'
            One-to-many mappings: ``'keep'`` (keep the original ID) or ``'error'`` (raise).
        db_path : default None
            Annotation SQLite path; ``None`` searches the default locations.
        inplace : default False
            AnnData/sctidy_object only; bool, ``True`` edits and returns the input.
        reference_policy : default 'error'
            AnnData/sctidy_object only: ``'error'`` raises if ``uns`` contains references to IDs
            that would change; ``'preserve'`` keeps them unchanged (recorded, not migrated).
        gene_symbol_column : default None
            Var column (AnnData) or column (DataFrame, other than ``gene_column``) with the data's
            own symbols. ``None`` detects one when most IDs are Ensembl gene IDs; ``False`` uses
            the database only.

        Returns
        -------
        for a DataFrame, ``dict`` with keys ``bulk_data`` (renamed copy) and ``mapping`` (per-ID
        table with ``original_id``, ``lookup_id``, ``from_type``, ``symbol``, ``output_id``,
        ``status``, ``duplicate_symbol``); for AnnData/sctidy_object, the same type with renamed
        ``var_names``, ``var['original_id']`` and ``uns['gene_id_renaming']``.

        Examples
        --------
        >>> converted = obj.convert_gene_ids_to_symbol(species='human', from_type='ENSEMBL')
        """
        from sctidy.core.gene_annotation_db import convert_gene_ids_to_symbol
        return convert_gene_ids_to_symbol(self, species=species, gene_column=gene_column, from_type=from_type, ambiguous=ambiguous, db_path=db_path, inplace=inplace, reference_policy=reference_policy, gene_symbol_column=gene_symbol_column)

    @single_threaded
    def genes_on_chromosomes(self, chromosomes, *, column='chromosome'):
        """Feature IDs on the given chromosomes; see ``genes_on_chromosomes``.

        Method form of ``sctidy.core.gene_positions.genes_on_chromosomes`` applied to this object.

        Parameters
        ----------
        chromosomes : required
            Chromosome name or sequence of names, e.g. ``'chrY'`` or ``['chrX', 'chrY']``.
        column : default 'chromosome'
            ``var`` column holding chromosome names.

        Returns
        -------
        ``list`` of ``var_names`` on the requested chromosomes, in ``var`` order.

        Examples
        --------
        >>> chr_y = obj.genes_on_chromosomes('chrY')
        """
        from sctidy.core.gene_positions import genes_on_chromosomes
        return genes_on_chromosomes(self, chromosomes, column=column)

    def update_gene_symbols(self, *, species=None, reference_policy='error'):
        """Update outdated gene symbols to current ones; see ``update_gene_symbols``.

        Method form of ``sctidy.core.gene_symbol_update.update_gene_symbols`` applied to this object.

        Parameters
        ----------
        species : default None
            ``'human'`` or ``'mouse'``; ``None`` uses the species recorded on each object (or its
            Ensembl gene IDs) and raises when it is unknown.
        reference_policy : default 'error'
            ``'error'`` raises if ``uns`` contains references to names that would change;
            ``'preserve'`` keeps them unchanged (recorded, not migrated).

        Returns
        -------
        ``sctidy_object`` with updated ``var_names`` (AnnData input is returned wrapped); a mapping
        gives a dict of them in input order.

        Examples
        --------
        >>> samples = obj.update_gene_symbols(species='human')
        """
        from sctidy.core.gene_symbol_update import update_gene_symbols
        return update_gene_symbols(self, species=species, reference_policy=reference_policy)

    def get_metadata(self, *, columns=None):
        """Cell metadata as a detached DataFrame; see ``get_metadata``.

        Method form of ``sctidy.core.single_cell.get_metadata`` applied to this object.

        Parameters
        ----------
        columns : default None
            Unique existing obs column names; ``None`` returns all.

        Returns
        -------
        ``pandas.DataFrame`` with ``obs_id`` plus the requested columns.

        Examples
        --------
        >>> table = obj.get_metadata(columns=['sample', 'celltype'])
        """
        from sctidy.core.single_cell import get_metadata
        return get_metadata(self, columns=columns)

    def get_features(self, *, columns=None):
        """Feature metadata as a detached DataFrame; see ``get_features``.

        Method form of ``sctidy.core.single_cell.get_features`` applied to this object.

        Parameters
        ----------
        columns : default None
            Unique existing var column names; ``None`` returns all.

        Returns
        -------
        ``pandas.DataFrame`` with ``feature_id`` plus the requested columns.

        Examples
        --------
        >>> table = obj.get_features(columns=['highly_variable'])
        """
        from sctidy.core.single_cell import get_features
        return get_features(self, columns=columns)

    def get_expression(self, *, source=None, obs_ids=None, feature_ids=None, order='original', copy=True, invert=False):
        """Expression values for selected cells and features; see ``get_expression``.

        Method form of ``sctidy.core.single_cell.get_expression`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` (uses the raw feature axis).
            ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
        obs_ids : default None
            Nonempty unique existing obs IDs; ``None`` selects all.
        feature_ids : default None
            Nonempty unique existing feature IDs of the source; ``None`` selects all.
        order : default 'original'
            ``'original'`` (stored axis order) or ``'request'`` (order of the given IDs).
        copy : default True
            Copy the selected matrix.
        invert : default False
            Keep the complement of each supplied selection in original order: ``obs_ids`` and
            ``feature_ids`` independently on the observation and source feature axes. Empty lists
            and all-false masks keep all; repeated exclusions count once. Selecting an entire axis
            or supplying no selection raises ``ValueError``.

        Returns
        -------
        ``Expression(matrix, obs_ids, feature_ids)`` NamedTuple.

        Examples
        --------
        >>> expression = obj.get_expression(source='layer:lognorm', feature_ids=['CD3E', 'MS4A1', 'LYZ'], order='request')
        """
        from sctidy.core.single_cell import get_expression
        return get_expression(self, source=source, obs_ids=obs_ids, feature_ids=feature_ids, order=order, copy=copy, invert=invert)

    @single_threaded
    def fetch_data(self, *, obs_columns=None, feature_ids=None, source=None, embeddings=None, max_values=1000000, invert=False):
        """Assemble obs columns, expression and embeddings into one table; see ``fetch_data``.

        Method form of ``sctidy.core.single_cell.fetch_data`` applied to this object.

        Parameters
        ----------
        obs_columns : default None
            Obs columns to include as ``obs:<name>``; ``None`` includes no metadata.
        feature_ids : default None
            Nonempty unique feature IDs to include as ``gene:<id>``; requires ``source``.
        source : default None
            Expression source for ``feature_ids`` (``'X'``, ``'layer:<key>'`` or ``'raw'``).
        embeddings : default None
            Unique obsm keys whose columns are added.
        max_values : default 1000000
            Nonnegative integer; raises if ``n_obs`` times the retained feature count exceeds it,
            before densification.
        invert : default False
            Keep the complement of each supplied selection in original order: ``feature_ids`` on
            the source feature axis. Empty lists and all-false masks keep all; repeated exclusions
            count once. Selecting an entire axis or supplying no selection raises ``ValueError``.

        Returns
        -------
        ``pandas.DataFrame`` with ``obs_id`` followed by the requested columns.

        Examples
        --------
        >>> table = obj.fetch_data(obs_columns=['celltype'], feature_ids=['CD3E', 'MS4A1'], source='layer:lognorm', embeddings=['X_umap'])
        """
        from sctidy.core.single_cell import fetch_data
        return fetch_data(self, obs_columns=obs_columns, feature_ids=feature_ids, source=source, embeddings=embeddings, max_values=max_values, invert=invert)

    @single_threaded
    def subset_by_ids(self, *, obs_ids=None, feature_ids=None):
        """Subset to exact cell and feature IDs; see ``subset_by_ids``.

        Method form of ``sctidy.core.single_cell.subset_by_ids`` applied to this object.

        Parameters
        ----------
        obs_ids : default None
            Nonempty unique existing obs IDs; ``None`` keeps all (original order).
        feature_ids : default None
            Nonempty unique existing var IDs; ``None`` keeps all (original order).

        Returns
        -------
        New object of the input type (``AnnData`` or ``sctidy_object``).

        Examples
        --------
        >>> t_cells = obj.subset_by_ids(obs_ids=adata.obs_names[adata.obs['celltype'] == 'T cell'])
        """
        from sctidy.core.single_cell import subset_by_ids
        return subset_by_ids(self, obs_ids=obs_ids, feature_ids=feature_ids)

    @single_threaded
    def feature_cv(self, *, source=None, feature_ids=None, max_values=1000000, invert=False):
        """Per-feature coefficient of variation; see ``feature_cv``.

        Method form of ``sctidy.pp.feature_statistics.feature_cv`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` (raw feature axis). ``None`` picks
            the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
        feature_ids : default None
            Nonempty unique feature IDs of the source; ``None`` selects all.
        max_values : default 1000000
            Nonnegative integer; raises if ``n_obs * n_selected_features`` exceeds it.
        invert : default False
            Keep the complement of each supplied selection in original order: ``feature_ids`` on
            the source feature axis. Empty lists and all-false masks keep all; repeated exclusions
            count once. Selecting an entire axis or supplying no selection raises ``ValueError``.

        Returns
        -------
        ``pandas.DataFrame`` with columns ``feature_id``, ``n_obs``, ``n_valid``, ``mean``, ``sd``,
        ``cv`` and ``status`` (``'ok'``, ``'negative_mean'``, ``'zero_mean'``,
        ``'insufficient_observations'`` or ``'all_missing'``).

        Examples
        --------
        >>> table = obj.feature_cv(source='layer:lognorm', feature_ids=['CD3E', 'MS4A1', 'LYZ'])
        """
        from sctidy.pp.feature_statistics import feature_cv
        return feature_cv(self, source=source, feature_ids=feature_ids, max_values=max_values, invert=invert)

    def remove_doublets_scdblfinder(self, *, source=None, library_column, unassessed='keep', expected_doublet_rate=None, doublet_rate_sd=None, cluster_column=None, n_features=1352, n_components=20, n_artificial=None, n_iter=3, min_cells=30, random_seed=42, overwrite=False):
        """scDblFinder doublet removal; see ``remove_doublets_scdblfinder``.

        Method form of ``sctidy.qc.doublets.remove_doublets_scdblfinder`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the
            source registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``,
            else ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none. Resolved for each object from its
            own registry.
        library_column : required
            Obs column of capture-library labels; must exist in every object. Required, as in
            ``run_scrublet`` and ``run_scdblfinder``: a sample is not assumed to be one capture
            library. For ``load_samples`` output with one library per sample pass ``'sample_id'``.
        unassessed : default 'keep'
            Cells with NA class (libraries below ``min_cells``): ``'keep'``, ``'drop'`` or
            ``'error'``, as in ``remove_doublets``.
        expected_doublet_rate : default None
            Rate strictly between 0 and 1, as a scalar or a mapping covering exactly the observed
            libraries of each object. ``None`` uses the 10x heuristic ``0.008 * n_library_cells /
            1000`` (R ``dbr.per1k``) as the expected rate; how it is used follows the platform
            recorded on import (``uns['sctidy']['import']['platform']``, set by ``load_samples``):
            ``'10x_chromium'`` uses it as R does; another platform makes the threshold data-driven
            (``doublet_rate_sd=1``, printed); no recorded platform uses it with a warning.
        doublet_rate_sd : default None
            R ``dbr.sd``: the tolerance around the expected rate within which the number of called
            doublets is not penalised when the threshold is chosen. ``None`` uses R's ``0.5 * rate
            + 0.025``, or ``1`` for a recorded non-10x platform without ``expected_doublet_rate``;
            a number in (0, 1] is used as given, and ``1`` makes the threshold depend only on the
            classification of artificial doublets (scDblFinder's advice when the rate is unknown).
            Recorded in the audit config (``rate_sd``, ``rate_sd_mode``, ``platform``).
        cluster_column : default None
            Optional obs column of cluster labels; enables the scDblFinder cluster-based doublet
            simulation. ``None`` uses random-pair simulation.
        n_features : default 1352
            Integer >= 3: number of features selected for scoring.
        n_components : default 20
            Integer >= 2: number of principal components (capped by the data size).
        n_artificial : default None
            Integer >= 10: number of artificial doublets. ``None`` uses ``min(25000, max(1500,
            ceil(0.8 * n_cells), 10 * n_clusters**2))`` (the cluster term only with
            ``cluster_column``).
        n_iter : default 3
            Integer >= 1: number of classifier training iterations.
        min_cells : default 30
            Integer >= 10: minimum number of nonzero cells for a library to be scored.
        random_seed : default 42
            Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label.
        overwrite : default False
            Python bool. Must be ``True`` when scDblFinder columns or record already exist.

        Returns
        -------
        One ``sctidy_object`` for a single input, or a ``sctidy_dict`` ``{sample_id:
        sctidy_object}`` for a mapping.

        Examples
        --------
        >>> cleaned = obj.remove_doublets_scdblfinder(library_column='sample_id')
        >>> cleaned = obj.remove_doublets_scdblfinder(library_column='sample_id', expected_doublet_rate=0.06, random_seed=1)
        """
        from sctidy.qc.doublets import remove_doublets_scdblfinder
        return remove_doublets_scdblfinder(self, source=source, library_column=library_column, unassessed=unassessed, expected_doublet_rate=expected_doublet_rate, doublet_rate_sd=doublet_rate_sd, cluster_column=cluster_column, n_features=n_features, n_components=n_components, n_artificial=n_artificial, n_iter=n_iter, min_cells=min_cells, random_seed=random_seed, overwrite=overwrite)

    @single_threaded
    def preview_qc_mad(self, *, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, min_diff='auto'):
        """Preview MAD-based QC thresholds without filtering; see ``preview_qc_mad``.

        Method form of ``sctidy.qc.filtering.preview_qc_mad`` applied to this object.

        Parameters
        ----------
        qc_columns : default None
            Sequence of unique obs metric columns. ``None`` uses the assay defaults:
            ``('nFeature_RNA', 'nCount_RNA', 'pct_mt')`` for RNA, ``('nFeature_Spatial',
            'nCount_Spatial')`` for Spatial (spots are not filtered on ``pct_mt`` unless it is
            listed). Names that collide with qc_table columns (``cell_id``, ``is_outlier``,
            ``outlier_*``, ``missing_*``) are rejected.
        batch_column : default 'sample_id'
            Obs column defining batches, or ``None`` for one batch (``all_cells``).
        n_mads : default 4
            Finite positive number of scaled MADs.
        directions : default None
            Per-metric ``'both'``/``'lower'``/``'higher'``; length 1 (or a string) is recycled,
            otherwise length must equal ``qc_columns``. ``None`` uses ``'both'`` for
            ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise (R's ``('both', 'both',
            'higher')`` for the RNA defaults).
        log_columns : default None
            Subset of ``qc_columns`` evaluated on ``log10(x + 1)``. ``None`` uses the
            ``nCount_*``/``nFeature_*`` metrics among them. Duplicates are rejected.
        min_diff : default 'auto'
            MAD method only. Minimum distance of a MAD bound from the batch median, on the
            evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'`` sets 1 percentage point
            for ``pct_mt`` when it is selected: in single-nucleus data most nuclei have ``pct_mt``
            near 0, so the plain MAD upper bound collapses to about 0 and removes many nuclei.
            ``None`` keeps the plain MAD bounds (scuttle default); a dict ``{metric: value}``
            (finite, >= 0) sets it per selected metric. Widened bounds are marked
            ``min_diff_applied`` in the audit thresholds and reported in one warning.

        Returns
        -------
        ``pandas.DataFrame`` with one row per metric x batch and columns ``metric``, ``direction``,
        ``scale``, ``batch``, ``min``, ``median``, ``mean``, ``max``, ``lower``, ``lower_n``,
        ``upper``, ``upper_n``, ``missing``, ``eval_lower``, ``eval_upper`` (bounds shown on the
        raw scale in ``lower``/``upper``, on the evaluation scale in ``eval_*``).

        Examples
        --------
        >>> qc_preview = obj.preview_qc_mad(batch_column='sample', n_mads=4)
        """
        from sctidy.qc.filtering import preview_qc_mad
        return preview_qc_mad(self, qc_columns=qc_columns, batch_column=batch_column, n_mads=n_mads, directions=directions, log_columns=log_columns, min_diff=min_diff)

    @single_threaded
    def filter_qc_mad(self, *, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, return_table=True, fixed_thresholds=None, overwrite=False, inplace=False, min_diff='auto'):
        """MAD-based QC filtering; see ``filter_qc_mad``.

        Method form of ``sctidy.qc.filtering.filter_qc_mad`` applied to this object.

        Parameters
        ----------
        qc_columns : default None
            Obs metric columns. ``None`` uses the assay defaults: ``('nFeature_RNA', 'nCount_RNA',
            'pct_mt')`` for RNA, ``('nFeature_Spatial', 'nCount_Spatial')`` for Spatial (spots are
            not filtered on ``pct_mt`` unless it is listed). Same collision rules as
            ``preview_qc_mad``.
        batch_column : default 'sample_id'
            Obs column defining batches (default: per-sample bounds, as in ``preview_qc_mad``), or
            ``None`` for one batch. A column absent from ``obs`` raises and names it; pass ``None``
            or the column that labels the samples.
        n_mads : default 4
            Finite positive number of scaled MADs.
        directions : default None
            Per-metric ``'both'``/``'lower'``/``'higher'``; length 1 (or a string) is recycled,
            otherwise length must equal ``qc_columns``. ``None`` uses ``'both'`` for
            ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise (R's ``('both', 'both',
            'higher')`` for the RNA defaults).
        log_columns : default None
            Subset of ``qc_columns`` evaluated on ``log10(x + 1)``. ``None`` uses the
            ``nCount_*``/``nFeature_*`` metrics among them.
        return_table : default True
            Python bool. ``True`` returns the dict with the qc_table; ``False`` returns only the
            filtered object.
        fixed_thresholds : default None
            ``None`` uses MAD outliers. A nonempty mapping ``{metric: (min, max)}`` on the raw
            scale (``None``/NaN for an open side, at least one finite bound, ``min <= max``)
            switches to inclusive fixed thresholds for those columns only; ``qc_columns``,
            ``n_mads``, ``directions`` and ``log_columns`` are then ignored, as in R.
        overwrite : default False
            Must be ``True`` when a ``qc_filter`` record already exists.
        inplace : default False
            When ``True``, the input is filtered in place (checked first on a read-only report so
            an all-removed result leaves it untouched).
        min_diff : default 'auto'
            MAD bounds only (ignored with ``fixed_thresholds``). Minimum distance of a MAD bound
            from the batch median, on the evaluation scale (scuttle ``isOutlier(min.diff)``).
            ``'auto'`` sets 1 percentage point for ``pct_mt`` when it is selected: in
            single-nucleus data most nuclei have ``pct_mt`` near 0, so the plain MAD upper bound
            collapses to about 0 and removes many nuclei. ``None`` keeps the plain MAD bounds
            (scuttle default); a dict ``{metric: value}`` (finite, >= 0) sets it per selected
            metric. Widened bounds are marked ``min_diff_applied`` in the audit thresholds and
            reported in one warning.

        Returns
        -------
        With ``return_table=True``, a ``dict`` with keys ``obj_filtered`` (filtered object),
        ``qc_table`` (DataFrame: ``cell_id``, the QC and batch columns, ``outlier_<metric>``
        (outlier or missing), ``missing_<metric>``, ``is_outlier``), ``outlier_cells`` (list of
        cell IDs) and ``thresholds`` (DataFrame: ``metric``, ``batch`` (``None`` without batch or
        for fixed thresholds), ``method`` (``'mad'``/``'fixed'``), ``scale``, ``lower``, ``upper``
        on the raw scale; NaN = no bound, or a batch without valid values). Otherwise the filtered
        object.

        Examples
        --------
        >>> qc_result = obj.filter_qc_mad(batch_column='sample', n_mads=4)
        >>> fixed = obj.filter_qc_mad(fixed_thresholds={'nFeature_RNA': (200, 6000), 'pct_mt': (None, 20)})
        """
        from sctidy.qc.filtering import filter_qc_mad
        return filter_qc_mad(self, qc_columns=qc_columns, batch_column=batch_column, n_mads=n_mads, directions=directions, log_columns=log_columns, return_table=return_table, fixed_thresholds=fixed_thresholds, overwrite=overwrite, inplace=inplace, min_diff=min_diff)

    @single_threaded
    def run_qc_report(self, *, sample_name='sample', qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, scatter_x=None, scatter_y=None, facet_column=None, fixed_thresholds=None, overwrite=False, min_diff='auto'):
        """MAD QC report with tables and plots; see ``run_qc_report``.

        Method form of ``sctidy.qc.filtering.run_qc_report`` applied to this object.

        Parameters
        ----------
        sample_name : default 'sample'
            Non-empty string stored as ``sample_name`` and as ``sample_id`` in the summary table
            (for a mapping: the title of the pooled plots; the summary table uses the mapping
            keys).
        qc_columns : default None
            Obs metric columns. ``None`` uses the assay defaults: ``('nFeature_RNA', 'nCount_RNA',
            'pct_mt')`` for RNA, ``('nFeature_Spatial', 'nCount_Spatial')`` for Spatial (spots are
            not filtered on ``pct_mt`` unless it is listed).
        batch_column : default 'sample_id'
            Obs column defining batches; ``None`` for one batch (then ``batch_summary_table`` is
            ``None``). Required for a mapping: present in every sample, no label in two samples.
        n_mads : default 4
            Finite positive number of scaled MADs.
        directions : default None
            Per-metric ``'both'``/``'lower'``/``'higher'``; length 1 (or a string) is recycled,
            otherwise length must equal ``qc_columns``. ``None`` uses ``'both'`` for
            ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise (R's ``('both', 'both',
            'higher')`` for the RNA defaults).
        log_columns : default None
            Subset of ``qc_columns`` evaluated on ``log10(x + 1)``. ``None`` uses the
            ``nCount_*``/``nFeature_*`` metrics among them.
        scatter_x : default None
            Obs metric for the x axis of the before/after scatter plot; ``None`` uses
            ``nCount_<assay>``. Computed like the QC metrics when absent.
        scatter_y : default None
            Obs metric for the y axis of the scatter plot; ``None`` uses ``nFeature_<assay>``.
        facet_column : default None
            Optional categorical obs column used as an additional facet in all three plots.
        fixed_thresholds : default None
            ``None`` keeps MAD filtering. A mapping ``{metric: (min, max)}`` switches to inclusive
            fixed thresholds (see ``filter_qc_mad``); ``qc_columns`` then become its names,
            ``log_columns`` empty and ``directions`` ``'both'``, as in R.
        overwrite : default False
            Forwarded to ``filter_qc_mad``; must be ``True`` when a ``qc_filter`` record already
            exists.
        min_diff : default 'auto'
            MAD bounds only (ignored with ``fixed_thresholds``). Minimum distance of a MAD bound
            from the batch median, on the evaluation scale (scuttle ``isOutlier(min.diff)``).
            ``'auto'`` sets 1 percentage point for ``pct_mt`` when it is selected: in
            single-nucleus data most nuclei have ``pct_mt`` near 0, so the plain MAD upper bound
            collapses to about 0 and removes many nuclei. ``None`` keeps the plain MAD bounds
            (scuttle default); a dict ``{metric: value}`` (finite, >= 0) sets it per selected
            metric. Widened bounds are marked ``min_diff_applied`` in the audit thresholds and
            reported in one warning.

        Returns
        -------
        ``sctidy_dict`` with keys ``sample_name``, ``params`` (``qc_cols``, ``batch_col``,
        ``n_mads``, ``directions``, ``log_cols``, ``fixed_thresholds``: ``None`` or ``{metric:
        (min, max)}`` with ``None`` for an open side, ``min_diff``: the resolved ``{metric:
        value}``, ``None`` with fixed thresholds), ``obj_filtered`` (a ``sctidy_object`` for one
        object, AnnData included; a ``sctidy_dict`` for a mapping, see below; all ``obs`` columns
        kept), ``qc_table``, ``outlier_cells``, ``thresholds`` (as in ``filter_qc_mad``),
        ``summary_table``, ``metric_summary_table``, ``batch_summary_table`` (``None`` without
        ``batch_column``) and ``plots``: plotnine ``scatter``, ``violin``, ``density``; ``before``
        and ``after``, each a dict of ``plot_qc_overview`` figures: ``'all'`` pools all samples on
        shared axes, followed by one entry per ``batch_column`` level as ``str`` (one entry keyed
        ``sample_name`` when ``batch_column`` is ``None``; ``after[sample_id]`` is ``None`` for a
        sample with no cells left), drawn with that sample's cutoffs and with before/after on
        shared axes. A sample named ``'all'`` raises ``ValueError``. Each overview is one row of
        panels; the ``pct_mt`` distribution x axis is cut to the bulk of cells and ``pct_mt`` is on
        a square-root axis in the scatter. For a mapping: ``obj_filtered`` is a ``sctidy_dict``
        ``{sample_id: sctidy_object}`` in input order, ``outlier_cells`` a ``sctidy_dict``
        ``{sample_id: [cell IDs]}``, ``summary_table`` has one row per sample,
        ``qc_table``/``thresholds``/``batch_summary_table`` are the per-sample tables stacked in
        input order (cell IDs as in each sample), ``metric_summary_table`` counts all cells, and
        the plots are those of the merged object: ``'all'`` overviews and the
        ``scatter``/``violin``/``density`` plots pool every sample. A sample that QC empties raises
        ``ValueError`` naming it.

        Examples
        --------
        >>> qc_report = obj.run_qc_report(sample_name='pbmc', batch_column='sample')
        >>> qc_report['plots']['after']['donorA']
        >>> qc = obj.run_qc_report()
        """
        from sctidy.qc.filtering import run_qc_report
        return run_qc_report(self, sample_name=sample_name, qc_columns=qc_columns, batch_column=batch_column, n_mads=n_mads, directions=directions, log_columns=log_columns, scatter_x=scatter_x, scatter_y=scatter_y, facet_column=facet_column, fixed_thresholds=fixed_thresholds, overwrite=overwrite, min_diff=min_diff)

    @single_threaded
    def spatial_autocorrelation(self, *, source=None, graph_key, library_column=None, features, n_permutations, random_seed):
        """Spatial autocorrelation (Moran's I); see ``spatial_autocorrelation``.

        Method form of ``sctidy.spatial.analysis.spatial_autocorrelation`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; must be real numeric
            in-memory storage, and requested features must be finite. ``None`` picks the one source
            registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
            Seurat's default input is ``scale.data``; Moran I does not change when a feature is
            shifted or multiplied by a positive constant, so log1p values give the same result as
            per-feature scaled values without clipping or regression.
        graph_key : required
            ``obsp`` key of a sparse, finite, binary (weights 1), symmetric graph with no
            cross-library edges; self loops are ignored.
        library_column : default None
            ``obs`` column identifying libraries; no missing values. ``None`` takes the library
            column recorded on the object (``uns['sctidy']['spatial']['library_column']``:
            ``'library_id'``, written by ``read_visium``, ``read_visium_hd``, ``read_stereoseq``
            and kept by subsetting, saving and ``run_samples_integration`` when every sample
            records it) and raises when none is recorded (single-cell objects record none).
        features : required
            Nonempty list of exact source feature IDs; request order is preserved.
        n_permutations : required
            Non-negative integer number of permutations; ``0`` skips permutation p-values
            (``p_value`` is NaN).
        random_seed : required
            Non-negative integer seed for the permutation RNG.

        Returns
        -------
        DataFrame with one row per library x feature and columns ``library``, ``feature_id``,
        ``n_obs`` (non-isolated observations), ``S0`` (sum of weights), ``morans_I``, ``p_value``,
        ``fdr``. Undefined tests (n < 3, no edges or constant values) are NaN.

        Examples
        --------
        >>> morans = obj.spatial_autocorrelation(source='layer:lognorm', graph_key='spatial_knn_connectivities', features=['IFIT1', 'ISG15'], n_permutations=199, random_seed=0)
        """
        from sctidy.spatial.analysis import spatial_autocorrelation
        return spatial_autocorrelation(self, source=source, graph_key=graph_key, library_column=library_column, features=features, n_permutations=n_permutations, random_seed=random_seed)

    @single_threaded
    def summarize_spatial_neighborhoods(self, *, graph_key, library_column=None, annotation_column=None):
        """Summarize spatial neighborhood composition; see ``summarize_spatial_neighborhoods``.

        Method form of ``sctidy.spatial.analysis.summarize_spatial_neighborhoods`` applied to this object.

        Parameters
        ----------
        graph_key : required
            ``obsp`` key of a sparse binary symmetric graph without cross-library edges (self loops
            ignored).
        library_column : default None
            ``obs`` column identifying libraries; used to validate that no edge crosses libraries.
            ``None`` takes the library column recorded on the object
            (``uns['sctidy']['spatial']['library_column']``: ``'library_id'``, written by
            ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and kept by subsetting, saving
            and ``run_samples_integration`` when every sample records it) and raises when none is
            recorded (single-cell objects record none).
        annotation_column : default None
            ``obs`` column with neighbour labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.

        Returns
        -------
        dict with ``neighborhoods`` (long DataFrame with ``obs_id``, ``neighbor_group``,
        ``neighbor_count``, ``n_neighbors``, ``n_labeled_neighbors``, ``proportion``) and ``obs``
        (detached copy of the input ``obs``).

        Examples
        --------
        >>> nbhd = obj.summarize_spatial_neighborhoods(graph_key='spatial_knn_connectivities', annotation_column='celltype')
        """
        from sctidy.spatial.analysis import summarize_spatial_neighborhoods
        return summarize_spatial_neighborhoods(self, graph_key=graph_key, library_column=library_column, annotation_column=annotation_column)

    @single_threaded
    def spatial_neighborhood_enrichment(self, *, graph_key, library_column=None, annotation_column=None, n_permutations, random_seed, exchangeability_strata=None, type_pairs=None, missing='fixed', max_memory_bytes=256 * 1024 ** 2):
        """Spatial neighborhood enrichment test; see ``spatial_neighborhood_enrichment``.

        Method form of ``sctidy.spatial.neighborhood_statistics.spatial_neighborhood_enrichment`` applied to this object.

        Parameters
        ----------
        graph_key : required
            ``obsp`` key of a sparse, finite, binary, symmetric graph with no cross-library edges;
            self loops are ignored.
        library_column : default None
            ``obs`` column identifying libraries; each library is tested separately. ``None`` takes
            the library column recorded on the object
            (``uns['sctidy']['spatial']['library_column']``: ``'library_id'``, written by
            ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and kept by subsetting, saving
            and ``run_samples_integration`` when every sample records it) and raises when none is
            recorded (single-cell objects record none).
        annotation_column : default None
            ``obs`` column with labels (nonmissing strings or finite real numbers). ``None`` uses
            the active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        n_permutations : required
            Integer >= 1, number of label shuffles.
        random_seed : required
            Non-negative integer seed.
        exchangeability_strata : default None
            Column name or list of ``obs`` columns (no missing values); labels are shuffled only
            within each combination of these columns.
        type_pairs : default None
            Iterable of two-label pairs to test (unordered, no duplicates; absent labels allowed).
            ``None`` tests all unordered pairs of observed labels, including self pairs.
        missing : default 'fixed'
            ``'fixed'`` keeps observations with missing labels at fixed positions (not shuffled,
            not counted); ``'error'`` raises if any label is missing.
        max_memory_bytes : default 256 * 1024 ** 2
            Positive integer budget for the estimated numeric workspace; a larger estimate raises
            ``MemoryError`` before computation.

        Returns
        -------
        DataFrame with one row per library x pair: ``library``, ``type_a``, ``type_b``,
        ``observed_count``, ``n_graph_edges``, ``usable_edge_total`` (edges with both endpoints
        labelled), ``null_mean``, ``null_sd``, ``effect`` (observed minus null mean),
        ``edge_fraction_residual``, ``z``, ``enrichment_p_value``, ``depletion_p_value``,
        ``status`` (``'ok'``, ``'absent_type'``, ``'no_usable_edges'``, ``'zero_null_sd'``),
        ``enrichment_fdr``, ``depletion_fdr``; analysis metadata in ``attrs['analysis']``.

        Examples
        --------
        >>> nhood_enrichment = obj.spatial_neighborhood_enrichment(graph_key='spatial_knn_connectivities', annotation_column='celltype', n_permutations=1000, random_seed=0)
        """
        from sctidy.spatial.neighborhood_statistics import spatial_neighborhood_enrichment
        return spatial_neighborhood_enrichment(self, graph_key=graph_key, library_column=library_column, annotation_column=annotation_column, n_permutations=n_permutations, random_seed=random_seed, exchangeability_strata=exchangeability_strata, type_pairs=type_pairs, missing=missing, max_memory_bytes=max_memory_bytes)

    @single_threaded
    def sctransform_glmgampoi(self, *, source=None, library_column, predictors, covariates, random_seed, min_cells=5, n_cells=None, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296):
        """SCTransform with glmGamPoi estimation; see ``sctransform_glmgampoi``.

        Method form of ``sctidy.spatial.sct.sctransform_glmgampoi`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when
            present. Its feature axis must equal ``var_names``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
            library is fitted independently.
        predictors : required
            Explicit list of unique obs columns used as regularized NB design (latent_var) terms.
            Numeric or explicit categorical (treatment contrasts); categorical predictors require
            ``as_is=True`` or ``return_corrected_umi=False``.
        covariates : required
            Explicit list of unique finite numeric obs columns used only in the post-clipping OLS
            (not NB predictors); ``[]`` disables the OLS.
        random_seed : required
            Unsigned 32-bit integer seed for sampling.
        min_cells : default 5
            Positive integer; genes must be detected in at least this many cells to be fitted.
        n_cells : default None
            Positive integer number of cells sampled for fitting, or ``None`` for all.
        n_genes : default 2000
            Positive integer number of fitting genes, or ``None`` for all.
        theta_regularization : default 'od_factor'
            ``'od_factor'`` or ``'log_theta'``.
        bw_adjust : default 3
            Bandwidth multiplier for SCT smoothing; finite and > 0.
        min_variance : default 'umi_median'
            Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
            number (finite or ``-Inf``).
        res_clip_range : default None
            ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
        scale_factor : default None
            ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target;
            requires ``return_corrected_umi=True``.
        nonreg_predictors : default ()
            List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
            treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu
            offset; must not overlap predictors, covariates or reserved names.
        do_regularize : default True
            Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate
            genes.
        exclude_poisson : default True
            Bool; ``False`` keeps Poisson candidates and caps their theta at the fitted mean / 1e-4
            (without ``batch_column``, the cap is skipped when ``fix_intercept`` or ``fix_slope``
            is set).
        residual_type : default 'pearson'
            ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
            ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and
            rejects covariates or explicit clipping.
        return_corrected_umi : default True
            Bool; write ``layers['sct_corrected']``.
        as_is : default False
            Keep per-cell regularized targets when inverting to corrected UMI; requires
            ``return_corrected_umi=True``.
        do_round : default True
            Round derived corrected values; requires ``return_corrected_umi=True``.
        do_pos : default True
            Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
        gmean_eps : default 1
            Positive finite real used with the geometric mean of full-library gene abundance.
        use_geometric_mean : default True
            Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
            regularization.
        use_geometric_mean_offset : default False
            Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
        fix_intercept : default False
            Bool; replace intercepts after SCT smoothing.
        fix_slope : default False
            Bool; replace slopes after SCT smoothing.
        batch_column : default None
            ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no
            NA) for batch-specific intercepts and slopes; incompatible with fix flags and geometric
            offset; cannot overlap predictors, nonreg_predictors or covariates.
        max_dense_bytes : default 4294967296
            Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting;
            never changes results.

        Returns
        -------
        One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
        ``layers['sct_corrected']`` (CSR, when requested) plus metadata under
        ``uns['sct_<method>']``; X, counts, axes and spatial metadata are preserved. Raises if the
        output layers or any ``sct_*`` metadata key already exist.

        Examples
        --------
        >>> adata = obj.sctransform_glmgampoi(source='layer:counts', library_column='sample', predictors=[], covariates=['pct_mt'], random_seed=1448145)
        """
        from sctidy.spatial.sct import sctransform_glmgampoi
        return sctransform_glmgampoi(self, source=source, library_column=library_column, predictors=predictors, covariates=covariates, random_seed=random_seed, min_cells=min_cells, n_cells=n_cells, n_genes=n_genes, theta_regularization=theta_regularization, bw_adjust=bw_adjust, min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor, nonreg_predictors=nonreg_predictors, do_regularize=do_regularize, exclude_poisson=exclude_poisson, residual_type=residual_type, return_corrected_umi=return_corrected_umi, as_is=as_is, do_round=do_round, do_pos=do_pos, gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean, use_geometric_mean_offset=use_geometric_mean_offset, fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def sctransform_v2(self, *, source=None, library_column, covariates, random_seed, min_cells=5, sctransform_version='0.4.3', n_cells=2000, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296):
        """SCTransform v2 residuals; see ``sctransform_v2``.

        Method form of ``sctidy.spatial.sct.sctransform_v2`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when
            present. Its feature axis must equal ``var_names``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
            library is fitted independently.
        covariates : required
            Explicit list of unique finite numeric obs columns used only in the post-clipping OLS
            (not NB predictors); ``[]`` disables the OLS.
        random_seed : required
            Unsigned 32-bit integer seed for sampling.
        min_cells : default 5
            Positive integer; genes must be detected in at least this many cells to be fitted.
        sctransform_version : default '0.4.3'
            Only ``'0.4.3'`` is accepted.
        n_cells : default 2000
            Positive integer number of cells sampled for fitting, or ``None`` for all.
        n_genes : default 2000
            Positive integer number of fitting genes, or ``None`` for all.
        theta_regularization : default 'od_factor'
            ``'od_factor'`` or ``'log_theta'``.
        bw_adjust : default 3
            Bandwidth multiplier for SCT smoothing; finite and > 0.
        min_variance : default 'umi_median'
            Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
            number (finite or ``-Inf``).
        res_clip_range : default None
            ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
        scale_factor : default None
            ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target;
            requires ``return_corrected_umi=True``.
        nonreg_predictors : default ()
            List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
            treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu
            offset; must not overlap predictors, covariates or reserved names.
        do_regularize : default True
            Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate
            genes.
        exclude_poisson : default True
            Bool; ignored for this method: Poisson exclusion is always forced on (the requested
            value is recorded separately in the metadata).
        residual_type : default 'pearson'
            ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
            ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and
            rejects covariates or explicit clipping.
        return_corrected_umi : default True
            Bool; write ``layers['sct_corrected']``.
        as_is : default False
            Keep per-cell regularized targets when inverting to corrected UMI; requires
            ``return_corrected_umi=True``.
        do_round : default True
            Round derived corrected values; requires ``return_corrected_umi=True``.
        do_pos : default True
            Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
        gmean_eps : default 1
            Positive finite real used with the geometric mean of full-library gene abundance.
        use_geometric_mean : default True
            Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
            regularization.
        use_geometric_mean_offset : default False
            Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
        fix_intercept : default False
            Bool; replace intercepts after SCT smoothing.
        fix_slope : default False
            Bool; replace slopes after SCT smoothing.
        batch_column : default None
            ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no
            NA) for batch-specific intercepts and slopes; incompatible with fix flags and geometric
            offset; cannot overlap predictors, nonreg_predictors or covariates.
        max_dense_bytes : default 4294967296
            Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting;
            never changes results.

        Returns
        -------
        One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
        ``layers['sct_corrected']`` (CSR, when requested) plus metadata under
        ``uns['sct_<method>']``; X, counts, axes and spatial metadata are preserved. Raises if the
        output layers or any ``sct_*`` metadata key already exist.

        Examples
        --------
        >>> adata = obj.sctransform_v2(source='layer:counts', library_column='sample', covariates=[], random_seed=1448145)
        """
        from sctidy.spatial.sct import sctransform_v2
        return sctransform_v2(self, source=source, library_column=library_column, covariates=covariates, random_seed=random_seed, min_cells=min_cells, sctransform_version=sctransform_version, n_cells=n_cells, n_genes=n_genes, theta_regularization=theta_regularization, bw_adjust=bw_adjust, min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor, nonreg_predictors=nonreg_predictors, do_regularize=do_regularize, exclude_poisson=exclude_poisson, residual_type=residual_type, return_corrected_umi=return_corrected_umi, as_is=as_is, do_round=do_round, do_pos=do_pos, gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean, use_geometric_mean_offset=use_geometric_mean_offset, fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def sctransform_glmgampoi_offset(self, *, source=None, library_column, covariates, random_seed, min_cells=5, n_cells=None, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296):
        """SCTransform glmGamPoi offset model; see ``sctransform_glmgampoi_offset``.

        Method form of ``sctidy.spatial.sct.sctransform_glmgampoi_offset`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when
            present. Its feature axis must equal ``var_names``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
            library is fitted independently.
        covariates : required
            Explicit list of unique finite numeric obs columns used only in the post-clipping OLS
            (not NB predictors); ``[]`` disables the OLS.
        random_seed : required
            Unsigned 32-bit integer seed for sampling.
        min_cells : default 5
            Positive integer; genes must be detected in at least this many cells to be fitted.
        n_cells : default None
            Positive integer number of cells sampled for fitting, or ``None`` for all.
        n_genes : default 2000
            Positive integer number of fitting genes, or ``None`` for all.
        theta_regularization : default 'od_factor'
            ``'od_factor'`` or ``'log_theta'``.
        bw_adjust : default 3
            Bandwidth multiplier for SCT smoothing; finite and > 0.
        min_variance : default 'umi_median'
            Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
            number (finite or ``-Inf``).
        res_clip_range : default None
            ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
        scale_factor : default None
            ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target;
            requires ``return_corrected_umi=True``.
        nonreg_predictors : default ()
            List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
            treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu
            offset; must not overlap predictors, covariates or reserved names.
        do_regularize : default True
            Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate
            genes.
        exclude_poisson : default True
            Bool; ``False`` keeps Poisson candidates and caps their theta at the fitted mean /
            1e-4.
        residual_type : default 'pearson'
            ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
            ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and
            rejects covariates or explicit clipping.
        return_corrected_umi : default True
            Bool; write ``layers['sct_corrected']``.
        as_is : default False
            Keep per-cell regularized targets when inverting to corrected UMI; requires
            ``return_corrected_umi=True``.
        do_round : default True
            Round derived corrected values; requires ``return_corrected_umi=True``.
        do_pos : default True
            Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
        gmean_eps : default 1
            Positive finite real used with the geometric mean of full-library gene abundance.
        use_geometric_mean : default True
            Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
            regularization.
        use_geometric_mean_offset : default False
            Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
        fix_intercept : default False
            Bool; replace intercepts after SCT smoothing.
        fix_slope : default False
            Bool; replace slopes after SCT smoothing.
        batch_column : default None
            ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no
            NA) for batch-specific intercepts and slopes; incompatible with fix flags and geometric
            offset; cannot overlap predictors, nonreg_predictors or covariates.
        max_dense_bytes : default 4294967296
            Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting;
            never changes results.

        Returns
        -------
        One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
        ``layers['sct_corrected']`` (CSR, when requested) plus metadata under
        ``uns['sct_<method>']``; X, counts, axes and spatial metadata are preserved. Raises if the
        output layers or any ``sct_*`` metadata key already exist.

        Examples
        --------
        >>> adata = obj.sctransform_glmgampoi_offset(source='layer:counts', library_column='sample', covariates=[], random_seed=1448145)
        """
        from sctidy.spatial.sct import sctransform_glmgampoi_offset
        return sctransform_glmgampoi_offset(self, source=source, library_column=library_column, covariates=covariates, random_seed=random_seed, min_cells=min_cells, n_cells=n_cells, n_genes=n_genes, theta_regularization=theta_regularization, bw_adjust=bw_adjust, min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor, nonreg_predictors=nonreg_predictors, do_regularize=do_regularize, exclude_poisson=exclude_poisson, residual_type=residual_type, return_corrected_umi=return_corrected_umi, as_is=as_is, do_round=do_round, do_pos=do_pos, gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean, use_geometric_mean_offset=use_geometric_mean_offset, fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def sctransform_nb_offset(self, *, source=None, library_column, covariates, random_seed, min_cells=5):
        """SCTransform negative-binomial offset model; see ``sctransform_nb_offset``.

        Method form of ``sctidy.spatial.sct.sctransform_nb_offset`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when
            present. Its feature axis must equal ``var_names``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
            library is fitted independently.
        covariates : required
            Explicit list of unique finite numeric obs columns used only in the post-clipping OLS
            (not NB predictors); ``[]`` disables the OLS.
        random_seed : required
            Unsigned 32-bit integer seed; validated and recorded only, since this method does no
            subsampling.
        min_cells : default 5
            Positive integer; genes must be detected in at least this many cells to be fitted.

        Returns
        -------
        One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
        ``layers['sct_corrected']`` (CSR, when requested) plus metadata under
        ``uns['sct_<method>']``; X, counts, axes and spatial metadata are preserved. Raises if the
        output layers or any ``sct_*`` metadata key already exist.

        Examples
        --------
        >>> adata = obj.sctransform_nb_offset(source='layer:counts', library_column='sample', covariates=[], random_seed=1448145)
        """
        from sctidy.spatial.sct import sctransform_nb_offset
        return sctransform_nb_offset(self, source=source, library_column=library_column, covariates=covariates, random_seed=random_seed, min_cells=min_cells)

    @single_threaded
    def sctransform_nb(self, *, source=None, library_column, covariates, random_seed, min_cells=5):
        """SCTransform negative-binomial model; see ``sctransform_nb``.

        Method form of ``sctidy.spatial.sct.sctransform_nb`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when
            present. Its feature axis must equal ``var_names``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
            library is fitted independently.
        covariates : required
            Explicit list of unique finite numeric obs columns used only in the post-clipping OLS
            (not NB predictors); ``[]`` disables the OLS.
        random_seed : required
            Unsigned 32-bit integer seed; validated and recorded only, since this method does no
            subsampling.
        min_cells : default 5
            Positive integer; genes must be detected in at least this many cells to be fitted.

        Returns
        -------
        One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
        ``layers['sct_corrected']`` (CSR, when requested) plus metadata under
        ``uns['sct_<method>']``; X, counts, axes and spatial metadata are preserved. Raises if the
        output layers or any ``sct_*`` metadata key already exist.

        Examples
        --------
        >>> adata = obj.sctransform_nb(source='layer:counts', library_column='sample', covariates=['pct_mt'], random_seed=1448145)
        """
        from sctidy.spatial.sct import sctransform_nb
        return sctransform_nb(self, source=source, library_column=library_column, covariates=covariates, random_seed=random_seed, min_cells=min_cells)

    @single_threaded
    def sctransform_nb_theta_given(self, *, source=None, library_column, predictors, covariates, random_seed, theta_given, min_cells=5, n_cells=None, n_genes=2000, theta_regularization='od_factor', bw_adjust=3, min_variance='umi_median', res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None, max_dense_bytes=4294967296):
        """SCTransform negative-binomial model with fixed theta; see ``sctransform_nb_theta_given``.

        Method form of ``sctidy.spatial.sct.sctransform_nb_theta_given`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer count matrix: ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` when
            present. Its feature axis must equal ``var_names``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        library_column : required
            ``None`` fits one pooled library; otherwise an obs column of nonempty strings, and each
            library is fitted independently.
        predictors : required
            Explicit list of unique obs columns used as regularized NB design (latent_var) terms.
            Numeric or explicit categorical (treatment contrasts); categorical predictors require
            ``as_is=True`` or ``return_corrected_umi=False``.
        covariates : required
            Explicit list of unique finite numeric obs columns used only in the post-clipping OLS
            (not NB predictors); ``[]`` disables the OLS.
        random_seed : required
            Unsigned 32-bit integer seed for sampling.
        theta_given : required
            Numeric Series or mapping keyed by the complete source gene axis; values positive
            finite or ``+Inf`` (not bool). Theta is fixed in the raw fit and still smoothed unless
            ``do_regularize=False``.
        min_cells : default 5
            Positive integer; genes must be detected in at least this many cells to be fitted.
        n_cells : default None
            Positive integer number of cells sampled for fitting, or ``None`` for all.
        n_genes : default 2000
            Positive integer number of fitting genes, or ``None`` for all.
        theta_regularization : default 'od_factor'
            ``'od_factor'`` or ``'log_theta'``.
        bw_adjust : default 3
            Bandwidth multiplier for SCT smoothing; finite and > 0.
        min_variance : default 'umi_median'
            Residual variance floor: ``'umi_median'``, ``'model_mean'``, ``'model_median'``, or a
            number (finite or ``-Inf``).
        res_clip_range : default None
            ``None`` (clip at ±sqrt(n_library/30)) or two ordered numeric bounds.
        scale_factor : default None
            ``None`` or a finite value > 0 that overrides depth for the corrected-UMI target;
            requires ``return_corrected_umi=True``.
        nonreg_predictors : default ()
            List of unique obs columns (latent_var_nonreg; numeric or explicit categorical with
            treatment contrasts) fitted as a full-cell fixed-theta NB with a regularized logMu
            offset; must not overlap predictors, covariates or reserved names.
        do_regularize : default True
            Bool; ``False`` skips SCT smoothing and outlier replacement and forces all candidate
            genes.
        exclude_poisson : default True
            Bool; ``False`` keeps Poisson candidates. The user-supplied ``theta_given`` values are
            not capped.
        residual_type : default 'pearson'
            ``'pearson'``, ``'deviance'`` or ``'none'``. Non-Pearson types require
            ``return_corrected_umi=False``; ``'none'`` writes no residual/corrected layers and
            rejects covariates or explicit clipping.
        return_corrected_umi : default True
            Bool; write ``layers['sct_corrected']``.
        as_is : default False
            Keep per-cell regularized targets when inverting to corrected UMI; requires
            ``return_corrected_umi=True``.
        do_round : default True
            Round derived corrected values; requires ``return_corrected_umi=True``.
        do_pos : default True
            Make derived corrected values nonnegative; requires ``return_corrected_umi=True``.
        gmean_eps : default 1
            Positive finite real used with the geometric mean of full-library gene abundance.
        use_geometric_mean : default True
            Bool; use the geometric (else arithmetic) mean as gene abundance for sampling and
            regularization.
        use_geometric_mean_offset : default False
            Bool; geometric fixed offset (eps 1); requires ``fix_intercept`` or ``fix_slope``.
        fix_intercept : default False
            Bool; replace intercepts after SCT smoothing.
        fix_slope : default False
            Bool; replace slopes after SCT smoothing.
        batch_column : default None
            ``None`` or an obs column with explicit categorical safe-ASCII levels (at least 2, no
            NA) for batch-specific intercepts and slopes; incompatible with fix flags and geometric
            offset; cannot overlap predictors, nonreg_predictors or covariates.
        max_dense_bytes : default 4294967296
            Positive integer memory guard (48 bytes per spot-gene entry) checked before fitting;
            never changes results.

        Returns
        -------
        One copied ``sctidy_object`` with ``layers['sct_residuals']`` (dense) and
        ``layers['sct_corrected']`` (CSR, when requested) plus metadata under
        ``uns['sct_<method>']``; X, counts, axes and spatial metadata are preserved. Raises if the
        output layers or any ``sct_*`` metadata key already exist.

        Examples
        --------
        >>> adata = obj.sctransform_nb_theta_given(source='layer:counts', library_column='sample', predictors=[], covariates=[], random_seed=1448145, theta_given=gene_theta)
        """
        from sctidy.spatial.sct import sctransform_nb_theta_given
        return sctransform_nb_theta_given(self, source=source, library_column=library_column, predictors=predictors, covariates=covariates, random_seed=random_seed, theta_given=theta_given, min_cells=min_cells, n_cells=n_cells, n_genes=n_genes, theta_regularization=theta_regularization, bw_adjust=bw_adjust, min_variance=min_variance, res_clip_range=res_clip_range, scale_factor=scale_factor, nonreg_predictors=nonreg_predictors, do_regularize=do_regularize, exclude_poisson=exclude_poisson, residual_type=residual_type, return_corrected_umi=return_corrected_umi, as_is=as_is, do_round=do_round, do_pos=do_pos, gmean_eps=gmean_eps, use_geometric_mean=use_geometric_mean, use_geometric_mean_offset=use_geometric_mean_offset, fix_intercept=fix_intercept, fix_slope=fix_slope, batch_column=batch_column, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def find_spatially_variable_features(self, *, source=None, features, coordinate_key='spatial', library_column=None, library, units, r_metric=5.0, n_features=2000, max_pairs=2000000):
        """Spatially variable features; see ``find_spatially_variable_features``.

        Method form of ``sctidy.spatial.variable_features.find_spatially_variable_features`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; must be real numeric
            in-memory storage. ``None`` picks the one source registered as natural-log1p normalized
            in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none. Seurat's default input is ``scale.data``; the normalized
            mark variogram does not change when a feature is shifted or multiplied by a positive
            constant, so log1p values give the same result as per-feature scaled values without
            clipping or regression.
        features : required
            Nonempty list of unique exact feature IDs of the source; output keeps this order.
        coordinate_key : default 'spatial'
            ``obsm`` key of a finite real n x 2 coordinate matrix; selected points must be
            noncoincident and span a positive-area bounding box. Default ``'spatial'``, where the
            scTidy spatial readers (and scanpy) store coordinates.
        library_column : default None
            ``obs`` column identifying libraries; must have no missing values. ``None`` takes the
            library column recorded on the object (``uns['sctidy']['spatial']['library_column']``:
            ``'library_id'``, written by ``read_visium``, ``read_visium_hd``, ``read_stereoseq``
            and kept by subsetting, saving and ``run_samples_integration`` when every sample
            records it) and raises when none is recorded (single-cell objects record none).
        library : required
            Scalar value of ``library_column`` selecting the single library to analyse (at least
            three observations).
        units : required
            Nonblank string describing coordinate units; recorded in ``attrs``, no conversion is
            done.
        r_metric : default 5.0
            Nonnegative real distance (in coordinate units) at which the variogram is read; the
            nearest grid radius is used, clamped to the grid endpoints.
        n_features : default 2000
            Non-negative integer; at most this many valid top-ranked features are flagged
            ``spatially_variable=True`` (not a significance threshold; ``0`` flags none).
        max_pairs : default 2000000
            Positive integer upper bound on ordered close coordinate pairs, checked before pair
            arrays are allocated; exceeding it raises ``ValueError``.

        Returns
        -------
        DataFrame in requested feature order with columns ``feature_id``, ``library``, ``n_obs``,
        ``r_metric``, ``r_requested``, ``r_used``, ``status`` (``'ok'``, ``'constant'``,
        ``'nonfinite'``, ``'numeric_overflow'``, ``'insufficient_density'``), ``rank`` (nullable
        Int64) and ``spatially_variable`` (nullable boolean); method metadata is stored in
        ``attrs``. Undefined rows keep NA metric, rank and flag.

        Examples
        --------
        >>> svf = obj.find_spatially_variable_features(source='layer:lognorm', features=['IFIT1', 'ISG15', 'MX1'], coordinate_key='spatial', library='slice1', units='pixel', r_metric=100.0)
        """
        from sctidy.spatial.variable_features import find_spatially_variable_features
        return find_spatially_variable_features(self, source=source, features=features, coordinate_key=coordinate_key, library_column=library_column, library=library, units=units, r_metric=r_metric, n_features=n_features, max_pairs=max_pairs)

    @single_threaded
    def run_pseudobulk_de(self, *, source=None, group, condition, biological_unit, reference, contrast, design_mode='independent', sample_column='sample_id', groupby=None, categorical_covariates=None, numeric_covariates=None, min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False, leave_one_out=False):
        """Pseudobulk differential expression; see ``run_pseudobulk_de``.

        Method form of ``sctidy.stats.differential_expression.run_pseudobulk_de`` applied to this object.

        Parameters
        ----------
        source : default None
            Count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; nonnegative integer counts.
            ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
            ``aggregate_pseudobulk`` registers its ``X`` as counts.
        group : required
            Group label selecting rows where ``obs[groupby] == group``.
        condition : required
            ``obs`` condition column; observed values must be exactly ``reference`` and
            ``contrast``.
        biological_unit : required
            ``obs`` biological unit column; unique per sample in ``'independent'`` mode, paired in
            ``'subject_fixed_effect'`` mode.
        reference : required
            Reference condition label.
        contrast : required
            Contrast condition label; log2 fold change is contrast / reference.
        design_mode : default 'independent'
            ``'independent'`` (at least 2 units per condition) or ``'subject_fixed_effect'``
            (complete reference/contrast pairs per unit, at least 2 pairs, no extra covariates).
        sample_column : default 'sample_id'
            ``obs`` column of sample IDs.
        groupby : default None
            ``obs`` column of group labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``), else the ``'group'`` column written by
            ``aggregate_pseudobulk``; it raises when neither exists.
        categorical_covariates : default None
            List of string ``obs`` covariates (independent mode only).
        numeric_covariates : default None
            List of numeric ``obs`` covariates (independent mode only).
        min_count : default 10
            Positive integer; ``'deseq2'``: minimum count per sample for the filter;
            ``'edger_qlf'``: ``filterByExpr`` ``min.count``.
        min_samples : default 2
            Positive integer; ``'deseq2'``: number of samples that must reach ``min_count``. Unused
            by ``'edger_qlf'``.
        alpha : default 0.05
            Real in (0, 1); DESeq2 ``results(alpha)`` for independent filtering. Unused by
            ``'edger_qlf'``.
        max_values : default 1000000
            Positive integer bound on selected matrix elements before densification.
        method : default 'deseq2'
            ``'deseq2'`` (native DESeq2 port; ``'pydeseq2'`` is a deprecated alias) or
            ``'edger_qlf'`` (native edgeR QL port).
        robust : default False
            Bool; robust QL prior, only valid with ``method='edger_qlf'``.
        leave_one_out : default False
            Refit after omitting each ``biological_unit`` in the selected group, removing both
            samples of a pair together. Each fit repeats filtering, normalization and estimation
            with the selected method.

        Returns
        -------
        DataFrame with one row per source feature: ``feature_id``, ``base_mean``,
        ``log2_fold_change``, ``lfc_se``, ``stat``, ``p_value``, ``fdr``, ``passed_filter`` (plus
        ``log_cpm`` for ``'edger_qlf'``); filtered features have NaN statistics. Design and backend
        metadata are in ``attrs``. With ``leave_one_out=True``, return a dict with this table under
        ``result`` and a ``leave_one_out`` table of full and reduced log2 fold changes, change,
        status and a nullable sign reversal flag per feature and omitted unit. When the input
        records a species (copied by ``aggregate_pseudobulk``), the DE table carries it in
        ``attrs['species']``.

        Examples
        --------
        >>> de_table = obj.run_pseudobulk_de(source='X', group='T cell', condition='condition', biological_unit='donor', reference='control', contrast='treated', method='deseq2')
        """
        from sctidy.stats.differential_expression import run_pseudobulk_de
        return run_pseudobulk_de(self, source=source, group=group, condition=condition, biological_unit=biological_unit, reference=reference, contrast=contrast, design_mode=design_mode, sample_column=sample_column, groupby=groupby, categorical_covariates=categorical_covariates, numeric_covariates=numeric_covariates, min_count=min_count, min_samples=min_samples, alpha=alpha, max_values=max_values, method=method, robust=robust, leave_one_out=leave_one_out)

    @single_threaded
    def run_milo_da(self, *, sample_column=None, design, nhoods_key='nhoods', model_contrasts=None, solver='pydeseq2', reml=True, max_iter=50, tol=1e-05):
        """Milo differential abundance; see ``run_milo_da``.

        Method form of ``sctidy.stats.milo.run_milo_da`` applied to this object.

        Parameters
        ----------
        sample_column : default None
            ``obs`` column of biological replicate sample IDs (nonempty strings, no missing
            values). ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; it raises when there is none or several.
        design : required
            Formula string such as ``'~ condition'``, ``'~ batch + condition'`` or ``'~ condition +
            (1 | donor)'``; terms are ``obs`` columns joined by ``+`` or ``*``, each constant
            within a sample; ``+ 0`` drops the intercept. Without ``model_contrasts`` the last
            coefficient is tested.
        nhoods_key : default 'nhoods'
            ``key_added`` used in ``build_milo_nhoods``.
        model_contrasts : default None
            R-style contrast over design coefficients, e.g. ``'conditionB - conditionA'`` (the
            intercept is then dropped).
        solver : default 'pydeseq2'
            ``'pydeseq2'`` (PyDESeq2 dispersions + likelihood-ratio test) or ``'edger'`` (edgeR QL
            F-test via the Python port). Ignored by the mixed model.
        reml : default True
            Bool; mixed model uses REML variance components. Ignored without random intercepts.
        max_iter : default 50
            Positive integer maximum mixed-model iterations.
        tol : default 1e-05
            Positive mixed-model convergence tolerance.

        Returns
        -------
        dict with ``results`` (DataFrame per neighbourhood, index ``'0'``, ``'1'``, ...:
        ``index_cell``, ``kth_distance``, ``log_fc`` (log2), ``log_cpm``, ``p_value``, ``fdr`` (BH;
        fixed-effect solvers only), ``spatial_fdr``; ``f_statistic`` for ``'edger'``; ``se``,
        ``t_value``, ``<column>_variance``, ``dispersion``, ``log_likelihood``, ``converged`` for
        the mixed model) and ``counts`` (AnnData of samples x neighbourhoods cell counts with
        sample covariates in ``obs``).

        Examples
        --------
        >>> milo_res = obj.run_milo_da(sample_column='sample', design='~ condition')
        >>> nhood_results = milo_res['results']
        """
        from sctidy.stats.milo import run_milo_da
        return run_milo_da(self, sample_column=sample_column, design=design, nhoods_key=nhoods_key, model_contrasts=model_contrasts, solver=solver, reml=reml, max_iter=max_iter, tol=tol)

    @single_threaded
    def annotate_milo_nhoods(self, *, groupby=None, nhoods_key='nhoods'):
        """Annotate Milo neighbourhoods by a categorical label; see ``annotate_milo_nhoods``.

        Method form of ``sctidy.stats.milo.annotate_milo_nhoods`` applied to this object.

        Parameters
        ----------
        groupby : default None
            Non-numeric ``obs`` column of cell labels without missing values. ``None`` uses the
            active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        nhoods_key : default 'nhoods'
            ``key_added`` used in ``build_milo_nhoods``.

        Returns
        -------
        dict with ``annotation`` (DataFrame indexed by neighbourhood with ``annotation`` and
        ``annotation_fraction``) and ``fractions`` (neighbourhoods x labels fractions).

        Examples
        --------
        >>> nhood_annot = obj.annotate_milo_nhoods(groupby='celltype')
        """
        from sctidy.stats.milo import annotate_milo_nhoods
        return annotate_milo_nhoods(self, groupby=groupby, nhoods_key=nhoods_key)

    @single_threaded
    def annotate_milo_nhoods_continuous(self, *, value_column, nhoods_key='nhoods'):
        """Annotate Milo neighbourhoods by a continuous value; see
        ``annotate_milo_nhoods_continuous``.

        Method form of ``sctidy.stats.milo.annotate_milo_nhoods_continuous`` applied to this object.

        Parameters
        ----------
        value_column : required
            Finite real numeric (not boolean) ``obs`` column, e.g. pseudotime or a score.
        nhoods_key : default 'nhoods'
            ``key_added`` used in ``build_milo_nhoods``.

        Returns
        -------
        DataFrame indexed by neighbourhood (``'0'``, ``'1'``, ...) with column ``mean``.

        Examples
        --------
        >>> nhood_pseudotime = obj.annotate_milo_nhoods_continuous(value_column='pseudotime')
        """
        from sctidy.stats.milo import annotate_milo_nhoods_continuous
        return annotate_milo_nhoods_continuous(self, value_column=value_column, nhoods_key=nhoods_key)

    @single_threaded
    def run_pseudobulk_design_de(self, *, source=None, group, condition, biological_unit, design_mode, design, contrast, sample_column='sample_id', groupby=None, min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False):
        """Pseudobulk differential expression with a custom design; see ``run_pseudobulk_design_de``.

        Method form of ``sctidy.stats.pseudobulk_design.run_pseudobulk_design_de`` applied to this object.

        Parameters
        ----------
        source : default None
            Count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; nonnegative integer counts.
            ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
            ``aggregate_pseudobulk`` registers its ``X`` as counts.
        group : required
            Group label selecting rows where ``obs[groupby] == group``.
        condition : required
            ``obs`` condition column (at least two conditions, each with at least 2 units).
        biological_unit : required
            ``obs`` biological unit column.
        design_mode : required
            ``'independent'`` or ``'subject_fixed_effect'``; in the latter the subject indicators
            must lie in the design column space and the contrast must not test them.
        design : required
            Full-rank numeric DataFrame indexed by exactly the selected sample IDs, containing an
            intercept in its column space and with positive residual df (e.g. from
            ``build_pseudobulk_design``).
        contrast : required
            Named Series or dict giving a weight for every design column (explicit zeros required);
            must be nonzero and estimable.
        sample_column : default 'sample_id'
            ``obs`` column of sample IDs.
        groupby : default None
            ``obs`` column of group labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``), else the ``'group'`` column written by
            ``aggregate_pseudobulk``; it raises when neither exists.
        min_count : default 10
            Positive integer; ``'deseq2'``: minimum count per sample for the filter;
            ``'edger_qlf'``: ``filterByExpr`` ``min.count``.
        min_samples : default 2
            Positive integer; ``'deseq2'``: number of samples that must reach ``min_count``. Unused
            by ``'edger_qlf'``.
        alpha : default 0.05
            Real in (0, 1); DESeq2 independent-filtering target. Unused by ``'edger_qlf'``.
        max_values : default 1000000
            Positive integer bound on selected matrix elements before densification.
        method : default 'deseq2'
            ``'deseq2'`` (native DESeq2 1.54.0 Wald port; ``'pydeseq2'`` is a deprecated alias) or
            ``'edger_qlf'`` (native edgeR 5.0.0 QL F-test).
        robust : default False
            Bool; robust QL prior, only valid with ``method='edger_qlf'``.

        Returns
        -------
        DataFrame with one row per source feature: ``feature_id``, ``base_mean``,
        ``log2_fold_change``, ``lfc_se``, ``stat``, ``p_value``, ``fdr``, ``passed_filter`` (plus
        ``log_cpm`` for ``'edger_qlf'``, where ``stat`` is the QL F and ``lfc_se`` is NaN);
        filtered features have NaN statistics. Design, contrast and backend metadata are in
        ``attrs``. When the input records a species, the table carries it in ``attrs['species']``.

        Examples
        --------
        >>> de_table = obj.run_pseudobulk_design_de(source='X', group='T cell', condition='condition', biological_unit='donor', design_mode='independent', design=design, contrast=contrast_weights)
        """
        from sctidy.stats.pseudobulk_design import run_pseudobulk_design_de
        return run_pseudobulk_design_de(self, source=source, group=group, condition=condition, biological_unit=biological_unit, design_mode=design_mode, design=design, contrast=contrast, sample_column=sample_column, groupby=groupby, min_count=min_count, min_samples=min_samples, alpha=alpha, max_values=max_values, method=method, robust=robust)

    @single_threaded
    def sketch_data(self, *, source=None, n_cells=5000, method='LeverageScore', features=None, layer_column=None, random_seed=123):
        """Sketch cells by leverage or uniform sampling; see ``sketch_data``.

        Method form of ``sctidy.stats.sample_density.sketch_data`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` holding log-normalized expression on the main
            feature axis; read only for ``'LeverageScore'``. ``None`` picks the one source
            registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        n_cells : default 5000
            Cells per layer: one integer, a sequence in layer order, or a ``{layer_label: int}``
            mapping.
        method : default 'LeverageScore'
            ``'LeverageScore'`` or ``'Uniform'``.
        features : default None
            Feature IDs for the leverage score; required for ``'LeverageScore'`` and must be
            ``None`` for ``'Uniform'``.
        layer_column : default None
            ``obs`` column splitting cells into Seurat ``data.<level>`` layers in first-appearance
            order; ``None`` uses one layer.
        random_seed : default 123
            Non-negative integer R seed.

        Returns
        -------
        dict with ``cells`` (selected obs names in ``adata`` order) and ``leverage_score`` (Series
        over all cells; 1.0 for ``'Uniform'``).

        Examples
        --------
        >>> sketch = obj.sketch_data(source='layer:lognorm', n_cells=2000, method='LeverageScore', features=hvg_list)
        """
        from sctidy.stats.sample_density import sketch_data
        return sketch_data(self, source=source, n_cells=n_cells, method=method, features=features, layer_column=layer_column, random_seed=random_seed)

    @single_threaded
    def sketch_data_by_group(self, *, source=None, groupby=None, n_cells=1000, method='Uniform', features=None, layer_column=None, min_cells_per_group=10, random_seed=123):
        """Sketch cells within groups; see ``sketch_data_by_group``.

        Method form of ``sctidy.stats.sample_density.sketch_data_by_group`` applied to this object.

        Parameters
        ----------
        source : default None
            As in ``sketch_data``; read only for ``'LeverageScore'``.
        groupby : default None
            ``obs`` column (string, categorical or integer; not bool) defining groups.
        n_cells : default 1000
            Cells per group: an integer, a sequence with one entry per group (or length 1), a
            ``{group: n}`` mapping (missing groups use its first value), or nested ``{group:
            {layer: n}}`` mappings covering every group.
        method : default 'Uniform'
            ``'Uniform'`` or ``'LeverageScore'``.
        features : default None
            As in ``sketch_data``.
        layer_column : default None
            As in ``sketch_data``.
        min_cells_per_group : default 10
            Non-negative integer; groups with fewer cells are kept whole.
        random_seed : default 123
            Non-negative integer base R seed.

        Returns
        -------
        dict with ``cells`` (selected obs names in ``adata`` order) and ``leverage_score`` (Series
        over all cells).

        Examples
        --------
        >>> training = obj.sketch_data_by_group(source='layer:lognorm', groupby='sample', n_cells=500, method='Uniform')
        """
        from sctidy.stats.sample_density import sketch_data_by_group
        return sketch_data_by_group(self, source=source, groupby=groupby, n_cells=n_cells, method=method, features=features, layer_column=layer_column, min_cells_per_group=min_cells_per_group, random_seed=random_seed)

    @single_threaded
    def quick_cor_test(self, *, source=None, response, groupby=None, cor_cutoff=None, top_prop=0.01, min_pct=0.1, min_cells=100):
        """Quick correlation screen of features against a response; see ``quick_cor_test``.

        Method form of ``sctidy.stats.sample_density.quick_cor_test`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` holding log-normalized expression on the main
            feature axis; "detected" means a stored entry for sparse input and a positive value for
            dense input. ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        response : required
            One ``obs`` column name (numeric, string or categorical; no missing values).
        groupby : default None
            ``obs`` column of groups (present categories in category order, otherwise
            first-appearance order; missing labels raise). ``None`` uses one group ``'all'``.
        cor_cutoff : default None
            Nonnegative minimum absolute correlation; intersected with the top-proportion selection
            when both are given.
        top_prop : default 0.01
            Proportion in (0, 1]; keeps the ``ceil(top_prop * n_genes)`` genes with largest
            absolute correlation. At least one of ``top_prop`` and ``cor_cutoff`` is required.
        min_pct : default 0.1
            Fraction in [0, 1]; genes must be detected in at least ``min_pct * n`` cells of the
            group.
        min_cells : default 100
            Integer >= 2; groups with fewer cells are skipped.

        Returns
        -------
        dict with ``features`` (union of selected genes over groups, in group order),
        ``features_by_group`` (``{group: list or None}``, ``None`` for skipped groups) and
        ``correlations`` (``{group: DataFrame}`` of responses x genes passing ``min_pct``).

        Examples
        --------
        >>> cor_res = obj.quick_cor_test(source='layer:lognorm', response='condition', groupby='celltype', top_prop=0.01)
        """
        from sctidy.stats.sample_density import quick_cor_test
        return quick_cor_test(self, source=source, response=response, groupby=groupby, cor_cutoff=cor_cutoff, top_prop=top_prop, min_pct=min_pct, min_cells=min_cells)

    @single_threaded
    def run_pls(self, *, source=None, response, features=None, n_comps=20, method='plsr'):
        """Partial least squares against a response; see ``run_pls``.

        Method form of ``sctidy.stats.sample_density.run_pls`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` holding the scaled (Seurat ``scale.data``)
            matrix; must be dense, except the CSR layer written by ``scale_data(mask_var=...)``.
            ``None`` uses ``'layer:scaled'`` (the ``scale_data`` output) and raises when that layer
            is absent; counts or log1p values are never substituted.
        response : required
            ``obs`` column name(s) or a DataFrame indexed by obs names (coded by ``model.matrix(~ .
            + 0)``), or a numeric array of n_obs or n_obs x q; missing values raise.
        features : default None
            Feature IDs to use; ``None`` uses every source feature.
        n_comps : default 20
            Positive integer number of components, capped at ``n_obs``; must not exceed ``min(n_obs
            - 1, n_features)``.
        method : default 'plsr'
            Only ``'plsr'`` is supported; ``'cppls'`` and ``'spls'`` raise ``NotImplementedError``.

        Returns
        -------
        dict with ``scores`` (cells x ``pls_k``), ``projection`` (features x ``pls_k``, Seurat
        feature loadings), ``loadings`` (PLS X loadings), ``stdev``, ``x_total_var``, ``R2`` and
        ``RMSEP`` (responses x models), ``response`` (coded Y DataFrame) and ``features`` (features
        used).

        Examples
        --------
        >>> pls_res = obj.run_pls(source='layer:scaled', response='condition', n_comps=10)
        """
        from sctidy.stats.sample_density import run_pls
        return run_pls(self, source=source, response=response, features=features, n_comps=n_comps, method=method)

    @single_threaded
    def find_sm_nn(self, *, reduction, landmarks, dims=None, k_nn=20, l2_norm=True):
        """Single-modality nearest neighbours to landmarks; see ``find_sm_nn``.

        Method form of ``sctidy.stats.sample_density.find_sm_nn`` applied to this object.

        Parameters
        ----------
        reduction : required
            Reduction name such as ``'pca'`` (reads ``obsm['X_pca']``) or an ``obsm`` key.
        landmarks : required
            Landmark obs names, or a sketch result dict with ``cells``; used in ``adata`` order.
        dims : default None
            0-based embedding column positions; ``None`` uses all.
        k_nn : default 20
            Integer > 2 neighbours per cell; reduced to ``n_landmarks - 1`` with a warning when
            there are fewer landmarks.
        l2_norm : default True
            Bool; L2-normalize embedding rows before the search.

        Returns
        -------
        dict with ``indices`` (n_obs x k, 0-based landmark positions), ``distances``, ``cells``
        (all obs names) and ``landmarks`` (landmark obs names in ``adata`` order).

        Examples
        --------
        >>> neighbors = obj.find_sm_nn(reduction='pca', landmarks=landmark_sketch, k_nn=20)
        """
        from sctidy.stats.sample_density import find_sm_nn
        return find_sm_nn(self, reduction=reduction, landmarks=landmarks, dims=dims, k_nn=k_nn, l2_norm=l2_norm)

    @single_threaded
    def find_mm_nn(self, *, reductions, landmarks, dims=None, k_nn=20, knn_range=200, l2_norm=True, fix_wnn_weights=None):
        """Multi-modality nearest neighbours to landmarks; see ``find_mm_nn``.

        Method form of ``sctidy.stats.sample_density.find_mm_nn`` applied to this object.

        Parameters
        ----------
        reductions : required
            List of at least two unique reduction names, one per modality.
        landmarks : required
            Landmark obs names or a sketch result dict with ``cells``.
        dims : default None
            List with one entry per reduction of 0-based column positions (``None`` entries use
            all); ``None`` uses all columns everywhere.
        k_nn : default 20
            Integer > 2; the result has ``max(20, k_nn)`` neighbours per cell.
        knn_range : default 200
            Positive integer per-modality candidate neighbours; capped at the number of landmarks
            with a warning and must be at least ``max(20, k_nn)``.
        l2_norm : default True
            Bool; L2-normalize embedding rows.
        fix_wnn_weights : default None
            Optional sequence of nonnegative preset weights, one per modality; ``None`` computes
            WNN weights.

        Returns
        -------
        dict with ``indices`` and ``distances`` (n_obs x k; 0-based landmark positions), ``cells``,
        ``landmarks``, and DataFrames ``weights``, ``sigma`` and ``nearest_dist`` (cells x
        reductions).

        Examples
        --------
        >>> neighbors = obj.find_mm_nn(reductions=['pca', 'pls'], landmarks=landmark_sketch, k_nn=20, fix_wnn_weights=[0.5, 0.5])
        """
        from sctidy.stats.sample_density import find_mm_nn
        return find_mm_nn(self, reductions=reductions, landmarks=landmarks, dims=dims, k_nn=k_nn, knn_range=knn_range, l2_norm=l2_norm, fix_wnn_weights=fix_wnn_weights)

    @single_threaded
    def generate_sample_object(self, *, neighbors, groupby=None, k_nn=5, normalization_method='ChiSquared', scale_factor=10000.0, rename_column=None, add_metadata=True, cells=None):
        """Method form of ``sctidy.stats.sample_density.generate_sample_object`` applied to this object.

        Parameters
        ----------
        neighbors : required
            Result dict of ``find_mm_nn`` or ``find_sm_nn`` (``indices``, ``cells``,
            ``landmarks``).
        groupby : default None
            ``obs`` column of samples; cells with missing labels are dropped; at least two levels
            required (categorical order, else C-locale sort). ``None`` uses the default sample
            column (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on
            reading), else the only one of ``sample_id``, ``sample``, ``orig.ident``,
            ``orig_ident`` in ``obs``; it raises when there is none or several.
        k_nn : default 5
            Positive integer number of leading neighbours used; must not exceed the stored
            neighbours.
        normalization_method : default 'ChiSquared'
            ``'ChiSquared'`` (``normalize_chi_squared``) or ``'LogNormalize'`` (``log1p(count /
            sample_total * scale_factor)``, 0 for empty samples).
        scale_factor : default 10000.0
            Positive scale factor for ``'LogNormalize'``.
        rename_column : default None
            ``obs`` column whose landmark values prefix the landmark labels; ``None`` uses landmark
            cell names.
        add_metadata : default True
            Bool; add ``obs`` columns that are constant within every sample, one row per sample.
        cells : default None
            Optional obs names restricting the counting cells (R ``cells.use``).

        Returns
        -------
        ``sctidy_object`` of samples x landmarks with normalized ``X``, raw counts in
        ``layers['counts']``, sample labels as ``obs_names`` (``_`` replaced by ``-``),
        ``var_names`` ``<label>_LM<i>``, ``var['landmark']`` and parameters in
        ``uns['sample_object']``.

        Examples
        --------
        >>> sample_obj = obj.generate_sample_object(neighbors=neighbors, groupby='sample', k_nn=5)
        """
        from sctidy.stats.sample_density import generate_sample_object
        return generate_sample_object(self, neighbors=neighbors, groupby=groupby, k_nn=k_nn, normalization_method=normalization_method, scale_factor=scale_factor, rename_column=rename_column, add_metadata=add_metadata, cells=cells)

    @single_threaded
    def prepare_sample_object(self, *, source=None, response, variable_features, modality='multi', reduction='pca', n_dims=30, add_hvg=True, groupby_cor_test=None, sketch_training=True, groupby_sketch=None, n_cells_per_group=1000, training_sketch_method='Uniform', n_cells_landmark=2000, landmark_sketch_method='LeverageScore', n_comps=10, k_nn=5, knn_range=200, l2_norm=True, fix_wnn_weights=(0.5, 0.5), training_cells=None, landmark_cells=None):
        """Prepare a sample object for density estimation; see ``prepare_sample_object``.

        Method form of ``sctidy.stats.sample_density.prepare_sample_object`` applied to this object.

        Parameters
        ----------
        source : default None
            Log-normalized expression source (``'X'``, ``'layer:<key>'`` or ``'raw'``) on the main
            feature axis. ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        response : required
            ``obs`` column name or list of names used as PLS response; checked for missing values
            on all cells. A single column is required when ``add_hvg=True``.
        variable_features : required
            Nonempty list of variable feature IDs.
        modality : default 'multi'
            ``'multi'`` (neighbours on ``reduction`` plus PLS) or ``'single'`` (PLS only).
        reduction : default 'pca'
            First reduction for ``'multi'`` mode (reduction name or ``obsm`` key).
        n_dims : default 30
            Positive integer number of leading ``reduction`` dimensions; truncated with a warning
            if larger than the embedding.
        add_hvg : default True
            Bool; add genes selected by ``quick_cor_test`` on the training cells.
        groupby_cor_test : default None
            ``groupby`` passed to ``quick_cor_test``.
        sketch_training : default True
            Bool; sketch training cells with ``sketch_data_by_group``. ``False`` trains on all
            cells and uses PLS scores directly.
        groupby_sketch : default None
            ``groupby`` for the training sketch.
        n_cells_per_group : default 1000
            ``n_cells`` for the training sketch.
        training_sketch_method : default 'Uniform'
            ``'Uniform'`` or ``'LeverageScore'`` for the training sketch.
        n_cells_landmark : default 2000
            ``n_cells`` for the landmark sketch.
        landmark_sketch_method : default 'LeverageScore'
            ``'LeverageScore'`` or ``'Uniform'`` for the landmark sketch.
        n_comps : default 10
            Positive integer number of PLS components.
        k_nn : default 5
            Passed to ``find_mm_nn``/``find_sm_nn`` (must be > 2).
        knn_range : default 200
            Passed to ``find_mm_nn``.
        l2_norm : default True
            Bool; L2-normalize embeddings in the neighbour search.
        fix_wnn_weights : default (0.5, 0.5)
            Preset modality weights for ``find_mm_nn``; ``None`` computes WNN weights.
        training_cells : default None
            Optional precomputed training cell names replacing the training sketch.
        landmark_cells : default None
            Optional precomputed landmark cell names replacing the landmark sketch; must be a
            subset of the training cells.

        Returns
        -------
        dict with ``training_cells``, ``features`` (PLS gene set), ``cor_test_features``,
        ``landmarks``, ``pls`` (``run_pls`` result), ``embedding`` (cells x components) and
        ``neighbors`` (``find_mm_nn``/``find_sm_nn`` result, input to ``generate_sample_object``).

        Examples
        --------
        >>> prep = obj.prepare_sample_object(source='layer:lognorm', response='condition', variable_features=hvg_list, groupby_sketch='sample')
        >>> neighbors = prep['neighbors']
        """
        from sctidy.stats.sample_density import prepare_sample_object
        return prepare_sample_object(self, source=source, response=response, variable_features=variable_features, modality=modality, reduction=reduction, n_dims=n_dims, add_hvg=add_hvg, groupby_cor_test=groupby_cor_test, sketch_training=sketch_training, groupby_sketch=groupby_sketch, n_cells_per_group=n_cells_per_group, training_sketch_method=training_sketch_method, n_cells_landmark=n_cells_landmark, landmark_sketch_method=landmark_sketch_method, n_comps=n_comps, k_nn=k_nn, knn_range=knn_range, l2_norm=l2_norm, fix_wnn_weights=fix_wnn_weights, training_cells=training_cells, landmark_cells=landmark_cells)

    @single_threaded
    def run_sample_differential_abundance(self, *, sample_column=None, groupby=None, samples, condition, biological_unit, reference, contrast, pair_column=None, categorical_covariates=None, numeric_covariates=None, groups=None, denominator='all', missing='error', alpha=0.05, leave_one_out=False):
        """Sample-level differential abundance; see ``run_sample_differential_abundance``.

        Method form of ``sctidy.stats.sample_differential_abundance.run_sample_differential_abundance`` applied to this object.

        Parameters
        ----------
        sample_column : default None
            ``obs`` column of sample IDs. ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; it raises when there is none or several.
        groupby : default None
            ``obs`` column of group labels (e.g. cell types). ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        samples : required
            Sample-level DataFrame with a ``sample_id`` column and the condition, unit, pair and
            covariate columns; reserved output column names are rejected.
        condition : required
            Column of nonempty string conditions; observed values must be exactly ``reference`` and
            ``contrast``.
        biological_unit : required
            Column of biological unit (subject) IDs; without ``pair_column``, units must not repeat
            and each condition needs at least 2.
        reference : required
            Reference condition label.
        contrast : required
            Contrast condition label (distinct from ``reference``).
        pair_column : default None
            Optional column declaring pairs (same partition as ``biological_unit``); each pair must
            have exactly one sample per condition (at least 2 pairs) and enters as a fixed effect.
        categorical_covariates : default None
            List of string covariate columns, treatment-coded with sorted first level as baseline.
        numeric_covariates : default None
            List of finite real numeric covariate columns.
        groups : default None
            Optional list of groups to test; ``None`` uses all.
        denominator : default 'all'
            ``'all'`` or ``'labeled'`` proportion denominator, as in ``summarize_composition``.
        missing : default 'error'
            ``'error'`` or ``'drop'`` handling of missing group labels, as in
            ``summarize_composition``.
        alpha : default 0.05
            Real in (0, 1) for the confidence interval level.
        leave_one_out : default False
            Refit after omitting each included ``biological_unit``, removing both samples of a pair
            together. Reuse sample proportions and rebuild the design and HC3 uncertainty.

        Returns
        -------
        DataFrame with one row per group: ``group``, ``reference``, ``contrast``,
        ``mean_proportion_reference``, ``mean_proportion_contrast``, ``raw_proportion_difference``,
        ``coefficient``, ``standard_error``, ``ci_low``, ``ci_high``, ``p_value``, ``fdr``,
        ``status`` (``'ok'``, ``'constant_proportion'``, ``'zero_residual_variance'``,
        ``'unestimable_uncertainty'``), ``n_samples``, ``n_biological_units``, ``residual_df``;
        design and exclusion metadata in ``attrs['analysis']``. With ``leave_one_out=True``, return
        a dict with this table under ``result`` and a ``leave_one_out`` table of full and reduced
        coefficients, change, status and a nullable sign reversal flag per group and omitted unit.

        Examples
        --------
        >>> da_table = obj.run_sample_differential_abundance(sample_column='sample', groupby='celltype', samples=sample_table, condition='condition', biological_unit='donor', reference='control', contrast='treated')
        """
        from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance
        return run_sample_differential_abundance(self, sample_column=sample_column, groupby=groupby, samples=samples, condition=condition, biological_unit=biological_unit, reference=reference, contrast=contrast, pair_column=pair_column, categorical_covariates=categorical_covariates, numeric_covariates=numeric_covariates, groups=groups, denominator=denominator, missing=missing, alpha=alpha, leave_one_out=leave_one_out)

    @single_threaded
    def run_trajectory_de(self, *, trajectory_column, counts_source=None, data_source=None, latent_columns=None, cells=None, features=None, log2_fc_cutoff=0.0, quantile_breaks=(1 / 3, 2 / 3), min_pct=0.1, min_count=10, pseudocount=1.0, complete_results=False, invert=False):
        """Trajectory differential expression (TrajDETest); see ``run_trajectory_de``.

        Method form of ``sctidy.trajectory.differential_expression.run_trajectory_de`` applied to this object.

        Parameters
        ----------
        trajectory_column : required
            Numeric (non-boolean) ``obs`` column with the trajectory variable (R ``traj.var``);
            finite on the selected cells.
        counts_source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` holding finite nonnegative whole-number counts
            used for the model. ``None`` picks the source registered as raw counts in
            ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none.
        data_source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` holding log1p-normalized data, used only for
            ``avg_log2_fc``/``pct``; must have the same feature IDs and order as ``counts_source``.
            ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        latent_columns : default None
            ``obs`` columns added to the design (R ``latent.vars``): numeric as is, bool as
            ``<name>TRUE``, strings as factors with C-locale sorted levels, categoricals in
            category order. No missing values; cannot repeat ``trajectory_column`` or be named
            ``'Traj'``.
        cells : default None
            Unique cell IDs to model (R ``samples``), in the given order; ``None`` uses all cells.
        features : default None
            Unique candidate feature IDs (R ``features``); ``None`` uses all features.
        log2_fc_cutoff : default 0.0
            Nonnegative; if nonzero, keep only filtered features with ``abs(avg_log2_fc) >=
            log2_fc_cutoff``.
        quantile_breaks : default (1 / 3, 2 / 3)
            Two probabilities in [0, 1] (R ``prob.break.point``); type-7 quantiles q1, q2 of the
            trajectory define the bottom group (``Traj <= q1``) and top group (``Traj > q2``).
        min_pct : default 0.1
            Nonnegative; passed as ``min.prop`` to ``filterByExpr``.
        min_count : default 10
            Nonnegative; ``filterByExpr`` ``min.count``.
        pseudocount : default 1.0
            Nonnegative pseudocount in the fold-change mean (R ``pseudocount.use``).
        complete_results : default False
            Bool; ``True`` returns all ``beta_*`` coefficients and test details.
        invert : default False
            Keep the complement of each supplied selection in original order: ``cells`` and
            ``features`` independently on the observation and source feature axes. Empty lists and
            all-false masks keep all; repeated exclusions count once. Selecting an entire axis or
            supplying no selection raises ``ValueError``.

        Returns
        -------
        DataFrame indexed by feature ID, sorted by ``p_value`` (stable, NaN last). Default columns
        ``gene_id``, ``beta_trajectory`` (R ``beta_Traj``), ``p_value``, ``fdr``, ``avg_log2_fc``,
        ``pct_1``, ``pct_2``; with ``complete_results=True`` also every ``beta_*`` column,
        ``name``, ``f_statistic``, ``df1``, ``df2``, ``log2_fold_change`` (glmGamPoi ``lfc``,
        coefficient contrast / log 2). ``p_value`` is R's raw ``p_Traj`` (QL F test) and ``fdr``
        its Benjamini-Hochberg adjustment (R ``adj_pval``); the R names stay inside the glmGamPoi
        port and the R-oracle comparison. When the object records a species, the table carries it
        in ``attrs['species']``.

        Examples
        --------
        >>> trajectory_de = obj.run_trajectory_de(trajectory_column='Pseudotime', counts_source='layer:counts', data_source='layer:lognorm')
        """
        from sctidy.trajectory.differential_expression import run_trajectory_de
        return run_trajectory_de(self._adata, trajectory_column=trajectory_column, counts_source=counts_source, data_source=data_source, latent_columns=latent_columns, cells=cells, features=features, log2_fc_cutoff=log2_fc_cutoff, quantile_breaks=quantile_breaks, min_pct=min_pct, min_count=min_count, pseudocount=pseudocount, complete_results=complete_results, invert=invert)

    @single_threaded
    def run_monocle2_trajectory(self, *, source=None, cell_type_column=None, target_cells=None, fraction=None, balance_samples=False, sample_column=None, rng='numpy', min_cells_expressed=20, min_mean_counts=0.1, ordering_genes=None, min_expression=0.1, min_cells=10, lower_detection_limit=0.5, dispersion_min_cells=1, remove_outliers=True, count_mode='integer', relative_expression=True, pseudocount=1.0, scaling=True, dimensions=2, n_principal_points=None, max_iter=20, sigma=0.001, lambda_value=None, gamma=10.0, tol=0.001, random_seed=42, root_cell=None, root_state=None, reverse=False, max_memory_bytes=1073741824, mean_expression_cutoff=0.1, dispersion_threshold_multiplier=1.0, max_variable_genes_for_de_test=2000, adjusted_p_value_cutoff=0.05, normalization_method='log', residual_formula=None, asympt_disp=None, extra_pois=None):
        """Monocle 2 trajectory; see ``run_monocle2_trajectory``.

        Method form of ``sctidy.trajectory.monocle2_trajectory.run_monocle2_trajectory`` applied to this object.

        Parameters
        ----------
        source : default None
            Count matrix: ``'X'`` or ``'layer:<name>'``. ``None`` picks the source registered as
            raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the
            only counts source (the object default from ``set_default_source`` chooses among
            several); it raises when there is none.
        cell_type_column : default None
            ``obs`` column of cell groups: strata for cell sampling (``prepare_trajectory_input``
            ``groupby``) and the groups of the automatic ordering-gene test. ``None`` uses the
            active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        target_cells : default None
            Cells to keep, forwarded to ``downsample_cells``; ``None`` with ``fraction=None`` keeps
            all cells (R ``build_trajectory_input_from_seurat`` uses 6000).
        fraction : default None
            Forwarded to ``downsample_cells``.
        balance_samples : default False
            Forwarded to ``downsample_cells``; requires ``target_cells``.
        sample_column : default None
            Forwarded to ``downsample_cells``.
        rng : default 'numpy'
            Forwarded to ``downsample_cells``: ``'numpy'`` or ``'r'``.
        min_cells_expressed : default 20
            Gene pre-filter: genes need counts > 0 in at least this many cells (R default 20);
            forwarded to ``build_trajectory_input``.
        min_mean_counts : default 0.1
            Gene pre-filter: minimum mean count (R default 0.1); forwarded to
            ``build_trajectory_input``.
        ordering_genes : default None
            Explicit ordering-gene IDs (skips differential testing). ``None`` selects genes
            automatically with ``select_monocle2_ordering_genes``.
        min_expression : default 0.1
            Detection threshold (``count > min_expression``) for gene filtering; see
            ``prepare_monocle2``.
        min_cells : default 10
            Genes detected in fewer cells are removed.
        lower_detection_limit : default 0.5
            Rounded-count detection threshold used for dispersion-fit eligibility.
        dispersion_min_cells : default 1
            A gene is eligible for dispersion fitting when its rounded-count detection count
            exceeds this value.
        remove_outliers : default True
            If true, Cook's-distance outlier genes are removed and the dispersion trend refitted.
        count_mode : default 'integer'
            ``'integer'`` or ``'rounded_reference'`` (accepts non-integer counts, rounded for size
            factors and dispersion). Also passed to the automatic DE step.
        relative_expression : default True
            If true, divide by size factors before transformation (and in the automatic DE
            response).
        pseudocount : default 1.0
            Pseudocount added before the log transform.
        scaling : default True
            If true, centre and scale each ordering gene (sample SD).
        dimensions : default 2
            Number of DDRTree reduced dimensions (integer from 1 to the smaller expression-matrix
            axis).
        n_principal_points : default None
            Number of DDRTree principal points (integer from 2 to the number of cells); ``None``
            uses ``calculate_monocle2_n_centers(n_cells)``.
        max_iter : default 20
            Maximum DDRTree iterations.
        sigma : default 0.001
            DDRTree entropy (soft-assignment bandwidth) scale.
        lambda_value : default None
            DDRTree tree-length penalty; ``None`` uses the DDRTree default (``5 * N``).
        gamma : default 10.0
            DDRTree soft-clustering weight.
        tol : default 0.001
            DDRTree relative objective-change tolerance.
        random_seed : default 42
            Integer seed for both cell sampling (``downsample_cells``) and DDRTree center
            initialisation.
        root_cell : default None
            Barcode used as the cell-tree root; see ``order_monocle2_cells``.
        root_state : default None
            Positive integer State from the initial ordering used to choose the root; mutually
            exclusive with ``root_cell``.
        reverse : default False
            If true, use the other end of the principal-graph diameter as root (automatic root
            only).
        max_memory_bytes : default 1024 ** 3
            Positive integer byte budget applied to each stage's memory estimate (preprocessing,
            DDRTree, ordering); exceeded budgets raise ``MemoryError``.
        mean_expression_cutoff : default 0.1
            Automatic selection: minimum mean expression for highly variable genes.
        dispersion_threshold_multiplier : default 1.0
            Automatic selection: genes need empirical dispersion >= multiplier x fitted trend.
        max_variable_genes_for_de_test : default 2000
            Automatic selection: maximum number of HVGs (highest empirical dispersion) passed to
            the DE test.
        adjusted_p_value_cutoff : default 0.05
            Automatic selection: genes with BH q below this value are selected.
        normalization_method : default 'log'
            Expression transform. ``'log'`` with no ``residual_formula`` keeps the
            ``prepare_monocle2`` log path; other values (``'none'``, ``'VST'``, ``'vstExprs'``)
            route through ``prepare_monocle2_expression``.
        residual_formula : default None
            Optional metadata formula whose effects are regressed out via
            ``prepare_monocle2_expression`` before DDRTree.
        asympt_disp : default None
            VST dispersion-trend intercept; ``None`` takes ``asymptDisp`` from the fitted
            dispersion trend when available.
        extra_pois : default None
            VST dispersion-trend slope; ``None`` takes ``extraPois`` from the fitted dispersion
            trend when available.

        Returns
        -------
        dict with every key of ``fit_monocle2_trajectory``, plus ``trajectory_input`` (``source``,
        ``sampling`` and ``gene_filter`` records, ``n_cells``, ``n_genes`` of the prepared counts).

        Examples
        --------
        >>> trajectory = obj.run_monocle2_trajectory(source='layer:counts', cell_type_column='celltype', root_state=1)
        """
        from sctidy.trajectory.monocle2_trajectory import run_monocle2_trajectory
        return run_monocle2_trajectory(self, source=source, cell_type_column=cell_type_column, target_cells=target_cells, fraction=fraction, balance_samples=balance_samples, sample_column=sample_column, rng=rng, min_cells_expressed=min_cells_expressed, min_mean_counts=min_mean_counts, ordering_genes=ordering_genes, min_expression=min_expression, min_cells=min_cells, lower_detection_limit=lower_detection_limit, dispersion_min_cells=dispersion_min_cells, remove_outliers=remove_outliers, count_mode=count_mode, relative_expression=relative_expression, pseudocount=pseudocount, scaling=scaling, dimensions=dimensions, n_principal_points=n_principal_points, max_iter=max_iter, sigma=sigma, lambda_value=lambda_value, gamma=gamma, tol=tol, random_seed=random_seed, root_cell=root_cell, root_state=root_state, reverse=reverse, max_memory_bytes=max_memory_bytes, mean_expression_cutoff=mean_expression_cutoff, dispersion_threshold_multiplier=dispersion_threshold_multiplier, max_variable_genes_for_de_test=max_variable_genes_for_de_test, adjusted_p_value_cutoff=adjusted_p_value_cutoff, normalization_method=normalization_method, residual_formula=residual_formula, asympt_disp=asympt_disp, extra_pois=extra_pois)

    @single_threaded
    def find_monocle3_gene_modules(self, *, preprocessing_key='monocle3_preprocessing', k=20, umap_n_neighbors=15, umap_metric='cosine', umap_min_dist=0.1, resolution=None, leiden_iter=1, partition_adjusted_p_value_cutoff=0.05, random_seed=2016, inplace=False, result_key='monocle3_gene_modules'):
        """Monocle 3 gene modules; see ``find_monocle3_gene_modules``.

        Method form of ``sctidy.trajectory.monocle3_gene_modules.find_monocle3_gene_modules`` applied to this object.

        Parameters
        ----------
        preprocessing_key : default 'monocle3_preprocessing'
            ``uns`` key of the preprocessing model (loadings, explained variance, feature IDs).
        k : default 20
            Gene kNN size for Leiden; must be below the retained gene count.
        umap_n_neighbors : default 15
            UMAP neighbor count on genes; must be below the retained gene count.
        umap_metric : default 'cosine'
            UMAP distance metric.
        umap_min_dist : default 0.1
            UMAP ``min_dist``.
        resolution : default None
            Leiden CPM resolution; ``None`` uses the ``cluster_monocle3_cells`` default (0.0001).
        leiden_iter : default 1
            Number of Leiden iterations.
        partition_adjusted_p_value_cutoff : default 0.05
            Holm-adjusted p-value threshold for supermodule (partition) links.
        random_seed : default 2016
            Seed for UMAP, its transform and the Leiden worker.
        inplace : default False
            If ``True``, also store a detached copy of the table in ``data.uns[result_key]``
            (existing key raises an error).
        result_key : default 'monocle3_gene_modules'
            ``uns`` key used when ``inplace=True``.

        Returns
        -------
        DataFrame indexed by gene with ``id``, ``module``, ``supermodule``, ``dim_1``, ``dim_2``;
        seed, algorithm and parameters in ``attrs``.

        Examples
        --------
        >>> modules = obj.find_monocle3_gene_modules(resolution=0.01)
        """
        from sctidy.trajectory.monocle3_gene_modules import find_monocle3_gene_modules
        return find_monocle3_gene_modules(self, preprocessing_key=preprocessing_key, k=k, umap_n_neighbors=umap_n_neighbors, umap_metric=umap_metric, umap_min_dist=umap_min_dist, resolution=resolution, leiden_iter=leiden_iter, partition_adjusted_p_value_cutoff=partition_adjusted_p_value_cutoff, random_seed=random_seed, inplace=inplace, result_key=result_key)

    @single_threaded
    def aggregate_monocle3_gene_expression(self, gene_groups, cell_groups, *, source=None, size_factor_column='monocle3_size_factor', normalization_method='log', pseudocount=1.0, gene_agg_fun='sum', cell_agg_fun='mean', scale_agg_values=True, min_agg_value=-3.0, max_agg_value=3.0, max_dense_bytes=256 * 1024 ** 2):
        """Aggregate expression over gene and cell groups; see ``aggregate_monocle3_gene_expression``.

        Method form of ``sctidy.trajectory.monocle3_gene_modules.aggregate_monocle3_gene_expression`` applied to this object.

        Parameters
        ----------
        gene_groups : required
            Unique gene-ID-indexed Series of group labels (no NA, all IDs in ``var_names``); may be
            a subset of genes.
        cell_groups : required
            Unique cell-ID-indexed Series of group labels (no NA, all IDs in ``obs_names``); may be
            a subset of cells.
        source : default None
            Finite nonnegative counts, ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported). ``None``
            picks the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none.
        size_factor_column : default 'monocle3_size_factor'
            ``obs`` column of positive size factors (unused for ``normalization_method='none'``).
        normalization_method : default 'log'
            ``'log'`` (``log10(count/SF + pseudocount)``, as R ``normalized_counts``),
            ``'size_only'`` (count/SF) or ``'none'``.
        pseudocount : default 1.0
            Positive pseudocount for ``'log'``; implicit zeros are included analytically.
        gene_agg_fun : default 'sum'
            Aggregation over genes in a group: ``'sum'`` or ``'mean'``.
        cell_agg_fun : default 'mean'
            Aggregation over cells in a group: ``'sum'`` or ``'mean'``.
        scale_agg_values : default True
            Bool; z-score each row across cell groups (sample SD) and clip; constant rows and
            single-group inputs become NA.
        min_agg_value : default -3.0
            Lower clipping bound for scaled values.
        max_agg_value : default 3.0
            Upper clipping bound for scaled values (must be >= ``min_agg_value``).
        max_dense_bytes : default 256 * 1024 ** 2
            Upper bound on the dense output size; exceeding it raises ``MemoryError``.

        Returns
        -------
        dict with ``expression`` (scaled or unscaled DataFrame, gene groups x cell groups),
        ``unscaled``, ``gene_support`` (``n_genes`` per gene group), ``cell_support`` (``n_cells``
        per cell group), ``parameters``.

        Examples
        --------
        >>> module_scores = obj.aggregate_monocle3_gene_expression(gene_modules, cell_groups, source='layer:counts')
        """
        from sctidy.trajectory.monocle3_gene_modules import aggregate_monocle3_gene_expression
        return aggregate_monocle3_gene_expression(self, gene_groups, cell_groups, source=source, size_factor_column=size_factor_column, normalization_method=normalization_method, pseudocount=pseudocount, gene_agg_fun=gene_agg_fun, cell_agg_fun=cell_agg_fun, scale_agg_values=scale_agg_values, min_agg_value=min_agg_value, max_agg_value=max_agg_value, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def compute_monocle3_graph_weights(self, *, reduction, neighbor_graph='knn', k=25):
        """Graph weights for the Monocle 3 graph test; see ``compute_monocle3_graph_weights``.

        Method form of ``sctidy.trajectory.monocle3_graph_test.compute_monocle3_graph_weights`` applied to this object.

        Parameters
        ----------
        reduction : required
            Reduction name of the embedding used for neighbors (e.g. ``'monocle3_umap'``).
        neighbor_graph : default 'knn'
            ``'knn'``, or ``'principal_graph'`` to keep only kNN edges whose closest principal
            nodes are identical or adjacent (requires ``uns['monocle3_graph']`` for the same
            cells).
        k : default 25
            Number of neighbors; integer >= 1 and smaller than the number of cells.

        Returns
        -------
        SciPy CSR sparse matrix (cells x cells) of row-standardized weights.

        Examples
        --------
        >>> graph_weights = obj.compute_monocle3_graph_weights(reduction='monocle3_umap', k=25)
        """
        from sctidy.trajectory.monocle3_graph_test import compute_monocle3_graph_weights
        return compute_monocle3_graph_weights(self, reduction=reduction, neighbor_graph=neighbor_graph, k=k)

    @single_threaded
    def run_monocle3_graph_test(self, *, source=None, reduction, neighbor_graph='knn', k=25, method='Moran_I', alternative='greater', size_factor_column='monocle3_size_factor', expression_transform='log10'):
        """Monocle 3 graph autocorrelation test; see ``run_monocle3_graph_test``.

        Method form of ``sctidy.trajectory.monocle3_graph_test.run_monocle3_graph_test`` applied to this object.

        Parameters
        ----------
        source : default None
            Raw counts to test, ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported). ``None`` picks
            the source registered as raw counts in ``uns['sctidy']['sources']``:
            ``'layer:counts'``, else ``X``, else the only counts source (the object default from
            ``set_default_source`` chooses among several); it raises when there is none, and with
            ``expression_transform='identity'`` (which tests the values as given).
        reduction : required
            Reduction name for the neighbor graph.
        neighbor_graph : default 'knn'
            ``'knn'`` or ``'principal_graph'`` (see ``compute_monocle3_graph_weights``).
        k : default 25
            Number of neighbors.
        method : default 'Moran_I'
            ``'Moran_I'`` or ``'Geary_C'``.
        alternative : default 'greater'
            ``'greater'``, ``'less'`` or ``'two-sided'``.
        size_factor_column : default 'monocle3_size_factor'
            ``obs`` column of positive finite size factors.
        expression_transform : default 'log10'
            ``'log10'`` (``log10(count/SF + 0.1)``; negative values give NA) or ``'identity'`` (raw
            layer values).

        Returns
        -------
        gene-indexed DataFrame with ``status``, ``reason``, ``morans_I`` or ``geary_C``,
        ``morans_test_statistic`` or ``geary_test_statistic``, ``p_value``, ``fdr``, moment
        columns, plus non-colliding ``var`` metadata; test settings in ``attrs``.

        Examples
        --------
        >>> graph_test = obj.run_monocle3_graph_test(source='layer:counts', reduction='monocle3_umap', neighbor_graph='principal_graph')
        """
        from sctidy.trajectory.monocle3_graph_test import run_monocle3_graph_test
        return run_monocle3_graph_test(self, source=source, reduction=reduction, neighbor_graph=neighbor_graph, k=k, method=method, alternative=alternative, size_factor_column=size_factor_column, expression_transform=expression_transform)

    @single_threaded
    def fit_monocle3_models(self, model_formula_str, *, source=None, expression_family='quasipoisson', size_factor_column='monocle3_size_factor', use_size_factors=None, offset=None, nb_size=None, inflation_formula_str='~ 1', max_iter=300, tol=1e-08):
        """Fit per-gene Monocle 3 regression models; see ``fit_monocle3_models``.

        Method form of ``sctidy.trajectory.monocle3_models.fit_monocle3_models`` applied to this object.

        Parameters
        ----------
        model_formula_str : required
            One-sided Patsy formula of ``obs`` covariates (e.g. ``'~ x + C(group)'``); only column
            names, ``C()``, ``Q()`` and ``ns(column, df=...)`` are allowed, no formula
            ``offset()``. Must give a full-rank design with positive residual df.
        source : default None
            Response matrix, ``'X'`` or ``'layer:<key>'`` (raw counts for count families; ``raw``
            unsupported). ``None`` picks the source registered as raw counts in
            ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none. Only for count families; ``gaussian`` and ``binomial`` need
            an explicit source.
        expression_family : default 'quasipoisson'
            One of ``'quasipoisson'``, ``'poisson'``, ``'gaussian'``, ``'binomial'`` (Bernoulli 0/1
            only), ``'negbinomial'``, ``'zipoisson'``, ``'zinegbinomial'``; others raise
            ``NotImplementedError``.
        size_factor_column : default 'monocle3_size_factor'
            ``obs`` column of positive finite size factors used for the ``log(SF)`` offset.
        use_size_factors : default None
            Bool; ``None`` means ``True``. ``False`` gives a zero baseline offset.
        offset : default None
            Optional barcode-indexed Series exactly matching the cells, added to the
            linear-predictor offset (count component only).
        nb_size : default None
            ``'negbinomial'`` only: fixed positive NB2 size. ``None`` estimates NB2 ``alpha =
            1/size`` by maximum likelihood.
        inflation_formula_str : default '~ 1'
            Zero-inflated families only: separate logit inflation design formula; must stay ``'~
            1'`` for other families.
        max_iter : default 300
            Positive integer maximum optimizer iterations.
        tol : default 1e-08
            Positive convergence tolerance.

        Returns
        -------
        dict with keys ``table`` (per-gene status/reason plus var metadata), ``models``,
        ``responses``, ``design``, ``design_info``, ``metadata``, ``offset``, ``cell_ids``,
        ``feature_metadata``, ``family``, ``formula``, ``nb_size``, ``use_size_factors``,
        ``source``, ``schema_version``, ``inflation_design``, ``inflation_design_info``,
        ``inflation_formula``, ``fit_diagnostics``.

        Examples
        --------
        >>> full_fit = obj.fit_monocle3_models('~ Pseudotime + C(sample)', source='layer:counts', expression_family='quasipoisson')
        """
        from sctidy.trajectory.monocle3_models import fit_monocle3_models
        return fit_monocle3_models(self, model_formula_str, source=source, expression_family=expression_family, size_factor_column=size_factor_column, use_size_factors=use_size_factors, offset=offset, nb_size=nb_size, inflation_formula_str=inflation_formula_str, max_iter=max_iter, tol=tol)

    @single_threaded
    def trajectory_sample_statistics(self, metadata=None, *, source=None, response_scale, pseudotime_column=None, donor_column, sample_column=None, features=None, numeric_covariates=(), categorical_covariates=(), branch_column=None, branches=None, group_column=None, group_value=None, spline_df=3, min_donors=6, min_cells=20, min_cells_per_donor=5, exploratory=False, max_dense_bytes=67108864, invert=False):
        """Sample-level trajectory statistics; see ``trajectory_sample_statistics``.

        Method form of ``sctidy.trajectory.sample_statistics.trajectory_sample_statistics`` applied to this object.

        Parameters
        ----------
        metadata : default None
            Cell metadata DataFrame indexed by exactly the same cell IDs (reordered by ID);
            required for DataFrame input. ``None`` uses ``obs``.
        source : default None
            ``'X'``, ``'raw'`` (own feature axis) or ``'layer:<name>'`` for AnnData; ``'table'``
            for DataFrame input. ``None`` picks the one source registered as natural-log1p
            normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none. For DataFrame input
            ``None`` means ``'table'``.
        response_scale : required
            Caller declaration: ``'continuous_expression'`` or ``'continuous_score'``; raw counts
            are not supported or transformed.
        pseudotime_column : default None
            Finite numeric metadata column of per-cell pseudotime. ``None`` uses the pseudotime
            column recorded on an AnnData/``sctidy_object``
            (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``,
            ``run_slingshot``, ``order_monocle3_cells``/``run_monocle3_trajectory`` and
            ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column
            is gone; DataFrame input needs it explicitly.
        donor_column : required
            Metadata column of biological donor IDs (nonblank strings); the cluster unit for
            inference.
        sample_column : default None
            Metadata column of sample IDs (nonblank strings); each sample must map to exactly one
            donor. ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; it raises when there is none or several. With ``metadata``, its columns are
            searched instead.
        features : default None
            Exact feature IDs to test, in order; ``None`` uses all source features.
        numeric_covariates : default ()
            Finite numeric metadata columns added as additive terms.
        categorical_covariates : default ()
            String metadata columns added as treatment-coded terms (sorted levels, first is
            reference); each level needs at least two donors.
        branch_column : default None
            Metadata column of branch labels; requires ``branches``. Adds branch main effects and
            spline-by-branch interactions.
        branches : default None
            Ordered list of at least two branch labels (first is reference); cells in other
            branches are excluded.
        group_column : default None
            Metadata column used to restrict the analysis to one group; must be given together with
            ``group_value``.
        group_value : default None
            Value of ``group_column`` selecting the cells analysed.
        spline_df : default 3
            Degrees of freedom of the natural cubic spline basis (quantile knots, built once on the
            selected cells); integer >= 1.
        min_donors : default 6
            Minimum number of donors (and of eligible donors per branch); integer >= 3.
        min_cells : default 20
            Minimum cells per feature after NA removal; integer >= 1.
        min_cells_per_donor : default 5
            Minimum cells per donor (per branch) for a donor to be eligible; the effective value is
            ``max(min_cells_per_donor, spline_df + 2)``.
        exploratory : default False
            Bool; ``True`` returns descriptive coefficients (including single-donor fits) with all
            p/q/SE/CI NA and no covariance.
        max_dense_bytes : default 67108864
            Upper bound on the estimated dense workspace; exceeding it raises ``MemoryError``.
        invert : default False
            Keep the complement of each supplied selection in original order: ``features`` on the
            source feature axis (columns for a DataFrame). Empty lists and all-false masks keep
            all; repeated exclusions count once. Selecting an entire axis or supplying no selection
            raises ``ValueError``.

        Returns
        -------
        dict with ``statistics`` (per feature and term: status, reason, cell/donor/sample counts,
        ranks, df, ``f_statistic``, ``p_value``, leverage, ``fdr`` (BH within each term)),
        ``coefficients``, ``design``, ``contrasts``, ``donor_support``, ``covariance``,
        ``feature_cells``, ``metadata``, ``parameters``. Terms are ``trend``, and with branches
        ``branch_interaction`` and ``branch_trend:<level>``.

        Examples
        --------
        >>> sample_stats = obj.trajectory_sample_statistics(source='layer:lognorm', response_scale='continuous_expression', pseudotime_column='Pseudotime', donor_column='donor', sample_column='sample', features=['GATA1', 'MPO'])
        """
        from sctidy.trajectory.sample_statistics import trajectory_sample_statistics
        return trajectory_sample_statistics(self, metadata, source=source, response_scale=response_scale, pseudotime_column=pseudotime_column, donor_column=donor_column, sample_column=sample_column, features=features, numeric_covariates=numeric_covariates, categorical_covariates=categorical_covariates, branch_column=branch_column, branches=branches, group_column=group_column, group_value=group_value, spline_df=spline_df, min_donors=min_donors, min_cells=min_cells, min_cells_per_donor=min_cells_per_donor, exploratory=exploratory, max_dense_bytes=max_dense_bytes, invert=invert)

    @single_threaded
    def remove_ambient_rna(self, raw=None, *, method='soupx', source='layer:counts', counts_source=False, cluster_column=None, contamination=None, cluster_resolution=0.5, cluster_dims=30, n_top_genes=2000, round_to_int=True, random_seed=42, soup_range=(0, 100), recompute_qc=True, species=None, estimate_arguments=None, decontx_arguments=None, overwrite=False):
        """Ambient RNA removal (SoupX / DecontX); see ``remove_ambient_rna``.

        Method form of ``sctidy.workflows.ambient_workflow.remove_ambient_rna`` applied to this object.

        Parameters
        ----------
        raw : default None
            Raw (unfiltered) droplets of each sample, usually the ``sctidy_dict`` of
            ``find_sample_paths(..., matrix='raw').load_samples(platform='10x_chromium',
            matrix='raw')`` with the same sample IDs as ``data``. Also accepted: a mapping
            ``{sample_id: path or object}``, a path template containing ``{sample}`` (e.g.
            ``'data/{sample}/outs/raw_feature_bc_matrix'``), or for one sample one path or object.
            A path is a 10x raw matrix directory or ``.h5``, or a Cell Ranger or STARsolo run
            directory, read as ``load_samples(platform='10x_chromium', matrix='raw')``; an object
            must hold the counts in ``source`` (a filtered or cell-filtered one raises). Must
            contain every cell barcode and every gene of the cells. Required for
            ``method='soupx'``; optional for ``'decontx'``, which then uses the raw droplets that
            are not cells as the ambient background (celda ``decontX(background=)``) and otherwise
            estimates it from the other clusters.
        method : default 'soupx'
            ``'soupx'``: clean-room SoupX (ambient profile from the empty droplets, one
            contamination fraction ``rho`` per sample from cluster marker genes, per-cluster
            subtraction). ``'decontx'``: the vendored DecontX model (decontX-python 0.3.0, port of
            the R DecontX of celda, now the Bioconductor package decontX; Yang et al. 2020), a
            Bayesian mixture fitted per sample on the same clusters that estimates the
            contamination of every cell and removes the expected ambient counts of each entry.
            DecontX separates native from ambient counts by the expression differences between
            clusters; when the clusters differ little, it overestimates the contamination, and
            SoupX is the better choice (docs/AMBIENT_RNA.md).
        source : default 'layer:counts'
            Raw UMI counts of the cells: ``'X'`` or ``'layer:<key>'``; it is replaced by the
            corrected counts (``X`` too when it holds the same matrix as the layer).
        counts_source : default False
            Python bool. Declares ``source`` as raw UMI counts when it is not registered as counts.
        cluster_column : default None
            Obs column of cluster labels used for marker selection and the per-cluster subtraction
            (SoupX) or as the cell populations of the mixture model (DecontX; at least two unless
            ``raw`` is given, as R decontX). ``None`` clusters each sample quickly (log-normalize,
            ``n_top_genes`` Seurat HVGs, scale with ``max_value=10``, ``cluster_dims`` PCs, SNN
            graph, Louvain at ``cluster_resolution``).
        contamination : default None
            ``None`` estimates ``rho`` per sample (``auto_estimate_ambient_contamination``); a
            sample whose estimate is unavailable raises. A number in [0, 1) sets ``rho`` for every
            sample; a mapping ``{sample_id: rho}`` sets it per sample (all samples). SoupX only.
        cluster_resolution : default 0.5
            Positive resolution of the quick clustering.
        cluster_dims : default 30
            Integer >= 2: principal components of the quick clustering (capped by the data size).
        n_top_genes : default 2000
            Integer >= 2: highly variable genes of the quick clustering.
        round_to_int : default True
            Python bool. ``True`` rounds the corrected counts to integers (needed by count-based
            steps such as doublet detection or SCTransform): stochastically for SoupX, to the
            nearest integer for DecontX (as decontX-python and celda). ``False`` keeps the
            fractional values.
        random_seed : default 42
            Non-negative integer seeding the quick clustering and the stochastic rounding (SoupX)
            or the DecontX initialisation.
        soup_range : default (0, 100)
            ``(lower, upper)``: droplets with ``lower < total counts < upper`` form the ambient
            pool. SoupX only.
        recompute_qc : default True
            Python bool. Recomputes existing ``nCount_RNA``, ``nFeature_RNA``, ``pct_mt``,
            ``pct_hb`` and ``pct_rb`` columns from the corrected counts.
        species : default None
            ``'human'`` or ``'mouse'``: gene patterns of the recomputed percentage columns.
            ``None`` uses the species recorded on each sample (or its Ensembl gene IDs); it is
            needed only when percentage columns are recomputed and raises then when unknown.
        estimate_arguments : default None
            Optional dict of extra arguments for ``auto_estimate_ambient_contamination`` (e.g.
            ``{'tfidf_min': 1.0, 'soup_quantile': 0.9}``). SoupX only.
        decontx_arguments : default None
            Optional dict of DecontX settings (``method='decontx'`` only): ``max_iter`` (500),
            ``delta`` (``(10.0, 10.0)``, Beta prior of the native and contaminated shares),
            ``estimate_delta`` (``True``) and ``convergence`` (0.001), the decontX-python and celda
            defaults.
        overwrite : default False
            Python bool. ``False`` raises when a sample already carries an ambient RNA record or an
            ``ambient_removed_fraction``, ``ambient_contamination`` (or older ``ambient_rho``)
            column; ``True`` replaces them.

        Returns
        -------
        ``sctidy_object`` for one sample, or ``sctidy_dict`` ``{sample_id: sctidy_object}`` in
        input order, with corrected counts, ``obs['ambient_removed_fraction']`` (per cell, the
        share of its counts removed) and the record ``uns['sctidy']['ambient_rna']`` (``method``,
        clusters used, removed fraction; for SoupX the sample's ``rho`` with its interval and
        support when estimated, which is one value per sample and so not repeated in ``obs``; for
        DecontX the fitted ``delta``, the mean and median contamination and the background used,
        with the per-cell estimate in ``obs['ambient_contamination']``).

        Examples
        --------
        >>> from sctidy.io.object_io import find_sample_paths, load_samples
        >>> raw_paths = find_sample_paths('data', platform='10x_chromium', matrix='raw')
        >>> raw = load_samples(raw_paths, platform='10x_chromium', matrix='raw')
        >>> corrected = obj.remove_ambient_rna(raw)
        """
        from sctidy.workflows.ambient_workflow import remove_ambient_rna
        return remove_ambient_rna(self, raw, method=method, source=source, counts_source=counts_source, cluster_column=cluster_column, contamination=contamination, cluster_resolution=cluster_resolution, cluster_dims=cluster_dims, n_top_genes=n_top_genes, round_to_int=round_to_int, random_seed=random_seed, soup_range=soup_range, recompute_qc=recompute_qc, species=species, estimate_arguments=estimate_arguments, decontx_arguments=decontx_arguments, overwrite=overwrite)

    @single_threaded
    def run_samples_integration(self, *, source=None, route=None, batch_column='sample_id', n_top_genes=2000, exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None, g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0, random_seed=42, max_dense_bytes=20000000000, overwrite=False, inplace=False, **removed):
        """Multi-sample integration workflow; see ``run_samples_integration``.

        Method form of ``sctidy.workflows.samples_workflow.run_samples_integration`` applied to this object.

        Parameters
        ----------
        source : default None
            Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) sharing the main var
            axis. ``None`` picks the source registered as raw counts in
            ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none. For a mapping, each sample is resolved and all must agree.
        route : default None
            ``'seurat'`` (Seurat 6.0.1 LogNormalize, vst with the split-layer consensus, ScaleData
            with regression) or ``'scanpy'`` (Scanpy ``normalize_total`` + ``log1p``, dispersion
            HVG on the log data with Scanpy's batch rule, ``scale`` without regression). ``None``
            follows the workflow: ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        batch_column : default 'sample_id'
            Obs column of nonblank string batch labels (Seurat split layers and Harmony
            ``group.by``); written from the mapping keys for mapping input.
        n_top_genes : default 2000
            Integer >= 2; number of variable features (capped at ``n_vars``).
        exclude_genes : default None
            Optional gene IDs removed from the variable features; at least two must remain.
        exclude_sex_genes : default False
            Bool. ``True`` also removes the built-in sex-linked genes of ``sex_genes`` for the
            object's species (all chrY genes plus ``XIST``/``TSIX``, or ``Xist``/``Tsix`` in mouse;
            gene names and Ensembl IDs, matched to ``var_names``) from the variable features, like
            ``exclude_genes``. No match warns and excludes nothing. Use it when samples of both
            sexes are integrated.
        run_cell_cycle : default False
            Bool; ``score_cell_cycle`` on ``layer:lognorm`` (split by batch when there are several)
            and regress ``S_Score`` and ``G2M_Score``; fewer than 5 matched S or G2M genes warn and
            skip it. Seurat route only (``True`` with ``route='scanpy'`` raises).
        s_genes : default None
            S-phase genes; ``None`` uses the list of the object's species (Seurat
            ``cc.genes.updated.2019``, or its mouse orthologues ``CC_GENES_2019_MOUSE``). Give
            together with ``g2m_genes``.
        g2m_genes : default None
            G2/M-phase genes; ``None`` uses the list of the object's species (see ``s_genes``).
        vars_to_regress : default None
            Obs columns regressed out in ``scale_data``; missing columns warn and are dropped; an
            empty sequence disables regression. ``None``: ``('pct_mt',)`` on the Seurat route, none
            on the Scanpy route; columns given with ``route='scanpy'`` raise (Scanpy ``scale`` does
            not regress).
        harmony_lambda : default 1.0
            Positive Harmony ridge penalty, or ``None`` for R harmony's automatic lambda.
        random_seed : default 42
            Integer in [0, 2**31-1] for PCA and Harmony.
        max_dense_bytes : default 20_000_000_000
            Positive byte limit forwarded to ``scale_data``.
        overwrite : default False
            Bool; allow replacing existing outputs of the composed steps.
        inplace : default False
            Bool; modify and return ``data`` (not allowed for mapping input).
        **removed
            Former doublet arguments ``run_doublet_detection``, ``min_cells_for_doublet``,
            ``scdblfinder_arguments``: rejected with a ``TypeError`` pointing to
            ``remove_doublets_scdblfinder``.

        Returns
        -------
        Object of the input type (AnnData for mapping input) with ``obs['pct_mt']``, HVG ``var``
        columns, ``layers['lognorm']`` and ``layers['scaled']``, PCA (``obsm['X_pca']``,
        ``varm['PCs']``, ``uns['pca']``), ``obsm['X_pca_harmony']`` (recorded as the default
        reduction, ``uns['sctidy']['defaults']['reduction']``) and a record in
        ``uns['sctidy']['workflows']['run_samples_integration']``; for a mapping of several
        samples, each sample's own ``uns['sctidy']`` records (import, QC, ambient RNA, ...) are
        kept under ``uns['sctidy']['samples'][sample_id]``, and the spatial library column
        (``uns['sctidy']['spatial']['library_column']``) is recorded on the merged object when
        every sample records the same one.

        Examples
        --------
        >>> integrated = obj.run_samples_integration(source='layer:counts')
        """
        from sctidy.workflows.samples_workflow import run_samples_integration
        return run_samples_integration(self, source=source, route=route, batch_column=batch_column, n_top_genes=n_top_genes, exclude_genes=exclude_genes, exclude_sex_genes=exclude_sex_genes, run_cell_cycle=run_cell_cycle, s_genes=s_genes, g2m_genes=g2m_genes, vars_to_regress=vars_to_regress, harmony_lambda=harmony_lambda, random_seed=random_seed, max_dense_bytes=max_dense_bytes, overwrite=overwrite, inplace=inplace, **removed)

    def __repr__(self):
        head = f"sctidy_object(cells={self._adata.n_obs}, features={self._adata.n_vars})"
        return '\n'.join([head] + [f'{label}: {text}' for label, text in _summary_rows(self._adata)])

    def _repr_html_(self):
        from html import escape
        rows = ''.join(f'<tr><th style="text-align:left;padding:0 8px 0 0;vertical-align:top">'
                       f'{escape(label)}</th><td style="text-align:left">{escape(text)}</td></tr>'
                       for label, text in _summary_rows(self._adata))
        return (f'<div style="border:1px solid #ccc;border-radius:4px;padding:6px 10px;'
                f'display:inline-block;font-family:monospace;font-size:12px">'
                f'<div style="font-weight:bold;margin-bottom:4px">sctidy_object '
                f'{escape(str(self._adata.n_obs))} cells &times; {escape(str(self._adata.n_vars))} features'
                f'</div><table style="border-collapse:collapse">{rows}</table></div>')

    def get_history(self):
        """Recorded analysis history as a DataFrame; see sctidy.core.history.get_history.

        Returns
        -------
        ``pandas.DataFrame``, one row per step, with columns ``step``, ``function`` (called name,
        e.g. a facade method), ``module``, ``input``, ``output`` (decoded summary), ``params``
        (dict of explicit non-default parameters), ``defaults`` (dict of effective default values),
        ``versions`` (dict of package versions) and ``timestamp`` (UTC ISO 8601).

        Examples
        --------
        >>> history = obj.get_history()
        """
        from sctidy.core.history import get_history
        return get_history(self)

    def tidy_records(self, path=None, *, keys=None):
        """One step record as a table; see sctidy.core.records.tidy_records.

        On a merged object the records kept per sample give one row (or block) per sample.

        Parameters
        ----------
        path : default None
            Dotted path of one record, e.g. ``'ambient_rna'``, ``'qc_filter.thresholds'``,
            ``'scdblfinder.removal'``. ``None`` lists the available records instead: one row per
            record and per dict/table inside it (entries such as history steps or cluster columns
            are not expanded; registries and history last) with ``kind`` (``'fields'``,
            ``'entries'``, ``'table'``, ``'value'`` or ``'list'``), ``level`` (``'sample'``, or
            ``'object'`` for a record of a merged object itself) and ``n_samples`` (samples holding
            it).
        keys : default None
            Optional list of field (or table column) names to keep, in that order; a name no sample
            has raises. Naming a list or array field keeps it as one value per row.

        Returns
        -------
        ``pandas.DataFrame`` as from ``tidy_records``.

        Examples
        --------
        >>> rho = obj.tidy_records('ambient_rna', keys=['rho', 'rho_low', 'rho_high'])
        """
        from sctidy.core.records import tidy_records
        return tidy_records(self, path, keys=keys)

    def methods_text(self):
        """English Methods text for the recorded history; see sctidy.core.history.methods_text.

        Returns
        -------
        ``str`` Methods text.

        Examples
        --------
        >>> methods = obj.methods_text()
        """
        from sctidy.core.history import methods_text
        return methods_text(self)

    # ------------------------------------------------------------------ chaining helpers
    def pipe(self, function, /, *args, **kwargs):
        """``function(obj, *args, **kwargs)``: passes this object as the first argument of any
        function, so a chain can call a function that has no method form (a module function, Scanpy
        or your own code) and continue with the result. It returns exactly what ``function``
        returns (a ``sctidy_object`` keeps the chain going; a table ends it). Nothing is recorded
        or converted by ``pipe`` itself: a scTidy function records its own history step and an
        ``@name`` in a verb condition resolves in the caller's scope, as with a direct call. Scanpy
        and other functions that check ``isinstance(x, AnnData)`` take ``obj.adata``;
        ``obj.native(sc.pp.pca, n_comps=30)`` runs such a function and records it.

        Parameters
        ----------
        function : required
            Callable taking this object as its first argument.
        *args
            Further positional arguments for ``function``.
        **kwargs
            Keyword arguments for ``function``.

        Returns
        -------
        the result of ``function(obj, *args, **kwargs)``.

        Examples
        --------
        >>> from sctidy.stats.sample_analysis import aggregate_pseudobulk
        >>> pseudobulk = obj.filter("cell_type == 'T cell'").pipe(aggregate_pseudobulk, sample_column='sample_id', groupby='condition', source='layer:counts')
        """
        return function(self, *args, **kwargs)

    def peek(self, n=10, *, max_columns=20, width=100) -> 'sctidy_object':
        """Prints the first ``n`` rows of the cell metadata (``obs``) as a ``peek`` table and returns
        this object unchanged, so a chain can show its metadata at any step: ``obj.filter('n_genes
        > 200').peek(5).run_pca(...)``. Display only: no mutation, copy or history step. In
        IPython/Jupyter the returned object is not displayed again when it is the statement's
        value.

        Parameters
        ----------
        n : default 10
            Positive integer: number of leading rows shown.
        max_columns : default 20
            Positive integer: maximum columns shown (fewer if they do not fit in ``width``).
        width : default 100
            Integer >= 40: maximum characters per printed line.

        Returns
        -------
        this ``sctidy_object`` itself (not a copy); the table is printed.

        Examples
        --------
        >>> obj = obj.filter('n_genes > 200').peek(5)
        """
        from sctidy.core.object_display import _note_shown, peek
        peek(self._adata.obs, n=n, max_columns=max_columns, width=width)
        _note_shown(self)        # the cell value is this object, not the printed obs frame
        return self

    def glimpse(self, *, max_items=5, max_columns=20, width=100) -> 'sctidy_object':
        """Prints the ``glimpse`` summary of the wrapped AnnData (shape, obs/var column types, layer
        and obsm keys) and returns this object unchanged, so it can sit inside a chain. Display
        only: no mutation, copy or history step.

        Parameters
        ----------
        max_items : default 5
            Positive integer: maximum values/items previewed per column or container.
        max_columns : default 20
            Positive integer: maximum columns or mapping keys listed.
        width : default 100
            Integer >= 40: maximum characters per printed line.

        Returns
        -------
        this ``sctidy_object`` itself (not a copy); the summary is printed.

        Examples
        --------
        >>> obj = obj.run_pca(source='layer:scaled').glimpse(max_items=3)
        """
        from sctidy.core.object_display import glimpse
        return glimpse(self, max_items=max_items, max_columns=max_columns, width=width)

    # ------------------------------------------------------------------ method forms of module functions
    def standardize_column_names(self, *, default_assay=None) -> 'sctidy_object':
        """Returns a copy of the input with obs/var (or DataFrame) columns renamed by the rules above;
        the input is not modified. Bulk objects use only the ``'.'`` -> ``'_'`` rule, plus the
        fixed QC names (``percent.mt`` -> ``pct_mt``, ``percent.rb``/``percent.ribo`` ->
        ``pct_rb``, ``percent.hb`` -> ``pct_hb``). A rename whose target already exists raises
        ``ValueError``, except QC pairs (e.g. ``percent.mt`` + ``pct_counts_mt``) whose values
        agree (``rtol=1e-5``, ``atol=1e-6``), which are merged. One ``ColumnsRenamedWarning`` lists
        the changes; none is issued when nothing changes, except that for AnnData input columns
        left unrenamed by a failed check (scanpy ``leiden``/``louvain`` without a recorded
        resolution, QC values differing from counts) are still reported (without an uns record).

        Method form of ``sctidy.core.column_names.standardize_column_names`` applied to this object.

        Parameters
        ----------
        default_assay : default None
            Non-empty Seurat default assay name used when several ``{assay}_snn_res.*`` graphs are
            present (its graph keeps the standard name, others are prefixed); ``None`` uses
            ``uns['sctidy']['import']['default_assay']``, and if unknown every graph keeps its
            prefix. Ignored for DataFrame input.

        Returns
        -------
        renamed copy of the same type. The mapping and per-column status (``renamed``,
        ``verified``, ``unverified``, ``logged``, ``inferred``, ``merged``) are recorded in
        ``uns['sctidy']['import']['renamed_columns']``, or in ``attrs['renamed_columns']`` for a
        DataFrame.

        Examples
        --------
        >>> obj = obj.standardize_column_names(default_assay='RNA')
        """
        from sctidy.core.column_names import standardize_column_names
        result = standardize_column_names(self, default_assay=default_assay)
        return result

    @single_threaded
    def add_gene_positions(self, *, gtf, gtf_key, gene_column=None, overwrite=False,
                           inplace=False) -> 'sctidy_object':
        """Matches the ``gene`` records of a GTF exactly to ``var_names`` (or ``var[gene_column]``) by
        the ``gene_id`` or ``gene_name`` attribute and writes ``var['chromosome']``,
        ``var['start']``, ``var['end']`` and ``var['strand']``, the columns read by
        ``run_infercnv`` and ``genes_on_chromosomes``. Ensembl IDs are compared without a version
        suffix. Genes matching no record, or whose key occurs in several records (duplicated gene
        names), stay without a position and are counted in one warning. Coordinates are kept as in
        the GTF (1-based, inclusive).

        Method form of ``sctidy.core.gene_positions.add_gene_positions`` applied to this object.

        Parameters
        ----------
        gtf : required
            Local GTF path (``.gtf`` or ``.gtf.gz``) with ``gene`` records.
        gtf_key : required
            GTF attribute matched to the gene identifiers: ``'gene_id'`` or ``'gene_name'``.
        gene_column : default None
            ``var`` column holding the identifiers; ``None`` uses ``var_names``.
        overwrite : default False
            Bool. Required when ``var`` already has a position column.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with ``var['chromosome']`` (string, missing if unmatched),
        ``var['start']``, ``var['end']`` (float, NaN if unmatched), ``var['strand']`` and a match
        summary in ``uns['gene_positions']``.

        Examples
        --------
        >>> obj = obj.add_gene_positions(gtf='refdata-gex-GRCh38-2024-A/genes/genes.gtf', gtf_key='gene_name')
        """
        from sctidy.core.gene_positions import add_gene_positions
        result = add_gene_positions(self, gtf=gtf, gtf_key=gtf_key, gene_column=gene_column,
                                    overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def add_monocle2_custom_group(self, state_to_group, *, output_column='custom_group',
                                  default_group_label=None, state_column='State', overwrite=True,
                                  inplace=False) -> 'sctidy_object':
        """Maps States to custom group labels and writes them to one ``obs`` column via
        ``set_metadata``; no trajectory is recomputed. States are looked up by their R
        ``as.character`` label (State 1 or 1.0 -> ``'1'``). Returns a copy unless ``inplace=True``.

        Method form of ``sctidy.trajectory.monocle2_differential.add_monocle2_custom_group`` applied to this object.

        Parameters
        ----------
        state_to_group : required
            Non-empty mapping from State labels (non-empty strings) to group labels (non-empty
            strings).
        output_column : default 'custom_group'
            Name of the ``obs`` column written.
        default_group_label : default None
            Label for unmapped States; ``None`` keeps the State label itself.
        state_column : default 'State'
            ``obs`` column holding States; must exist with no NA.
        overwrite : default True
            Python bool; if false, an existing ``output_column`` raises.
        inplace : default False
            Python bool; if true, modify ``data`` and return it.

        Returns
        -------
        the updated object of the same kind (AnnData, ``sctidy_object``, or trajectory dict with
        updated ``cds``).

        Examples
        --------
        >>> obj = obj.add_monocle2_custom_group({'1': 'early', '2': 'fate_a', '3': 'fate_b'}, output_column='custom_group')
        """
        from sctidy.trajectory.monocle2_differential import add_monocle2_custom_group
        result = add_monocle2_custom_group(self, state_to_group, output_column=output_column,
                                           default_group_label=default_group_label,
                                           state_column=state_column, overwrite=overwrite,
                                           inplace=inplace)
        return result

    @single_threaded
    def add_monocle2_trajectory_to_anndata(self, trajectory, *, key_added='monocle2',
                                           stability=None, inplace=False) -> 'sctidy_object':
        """Writes ``obs['<key>_pseudotime']``, ``obs['<key>_State']`` and ``obs['<key>_branch']``
        (categorical), ``obsm['X_<key>']`` (DDRTree coordinates) and ``uns['<key>']`` (principal
        nodes/edges tables, root, terminal and branch node IDs); optionally stability columns.
        Cells absent from the trajectory get missing values. Existing keys are never overwritten.
        Returns a modified copy unless ``inplace=True``.

        Method form of ``sctidy.trajectory.monocle2_ext_anndata.add_monocle2_trajectory_to_anndata`` applied to this object.

        Parameters
        ----------
        trajectory : required
            ``order_monocle2_cells`` / ``fit_monocle2_trajectory`` result whose cell IDs are all in
            ``obs_names`` and whose ``cells`` table has ``Pseudotime``, ``State`` and coordinates
            (``x``/``y``/``dim_*``).
        key_added : default 'monocle2'
            Non-blank key prefix without slash or whitespace; all derived keys must be new.
        stability : default None
            Optional ``assess_monocle2_trajectory_stability`` result; adds
            ``obs['<key>_stability_flagged']`` and ``obs['<key>_pseudotime_iqr']``.
        inplace : default False
            Boolean; if true, modify and return ``data``.

        Returns
        -------
        AnnData or ``sctidy_object`` (same kind as ``data``) with the new keys;
        ``obs['<key>_pseudotime']`` is recorded as the default pseudotime column
        (``uns['sctidy']['defaults']['pseudotime']``).

        Examples
        --------
        >>> obj = obj.add_monocle2_trajectory_to_anndata(trajectory, key_added='monocle2')
        """
        from sctidy.trajectory.monocle2_ext_anndata import add_monocle2_trajectory_to_anndata
        result = add_monocle2_trajectory_to_anndata(self, trajectory, key_added=key_added,
                                                    stability=stability, inplace=inplace)
        return result

    @single_threaded
    def map_umap_to_monocle3(self, umap_coordinates_file, *, overwrite=True,
                             inplace=False) -> 'sctidy_object':
        """Ports R ``map_umap_to_monocle3``: reads a CSV of Seurat UMAP coordinates, writes them to
        ``obsm['X_umap']`` and subsets the object to the cells shared with the CSV, in input order.
        Duplicate CSV IDs and non-finite coordinates are rejected; other reductions are kept.

        Method form of ``sctidy.trajectory.monocle3_trajectory.map_umap_to_monocle3`` applied to this object.

        Parameters
        ----------
        umap_coordinates_file : required
            Path to a CSV with columns ``cell_id``, ``UMAP_1``, ``UMAP_2``; at least one ID must
            match ``obs_names``.
        overwrite : default True
            Bool; if ``False`` and ``obsm['X_umap']`` already exists, raise an error.
        inplace : default False
            Bool; if ``True``, write ``obsm['X_umap']`` into ``data`` and return it. Requires every
            cell to be present in the CSV and a non-view input.

        Returns
        -------
        AnnData (or ``sctidy_object`` when given one) subset to the shared cells with
        ``obsm['X_umap']`` set; with ``inplace=True``, the input object.

        Examples
        --------
        >>> obj = obj.map_umap_to_monocle3('seurat_umap.csv')
        """
        from sctidy.trajectory.monocle3_trajectory import map_umap_to_monocle3
        result = map_umap_to_monocle3(self, umap_coordinates_file, overwrite=overwrite,
                                      inplace=inplace)
        return result

    @single_threaded
    def run_monocle3_trajectory(self, *, source=None, cell_type_column=None,
                                root_cell_type_label=None, root_cell_ids=None,
                                umap_coordinates_file=None, n_dims=50, n_centers=None,
                                n_neighbors=15, k=20, resolution=0.001, graph_test_k=25,
                                adjusted_p_value_cutoff=0.05, add_pseudotime=True, random_seed=42,
                                inplace=False, overwrite=False) -> 'sctidy_object':
        """Ports R ``run_monocle3_trajectory`` natively: detection filtering on the counts layer (>10
        cells, relaxed to >5 with a warning when fewer than 100 genes pass),
        ``preprocess_monocle3_cds``, ``reduce_monocle3_dimension``, optional
        ``map_umap_to_monocle3``, Leiden CPM clustering at resolution 1e-3, partition-specific
        ``learn_monocle3_graph`` with the R center count ``max(50, min(200, cells // 10))``,
        ``order_monocle3_cells`` and the principal-graph test. Root precedence follows R:
        ``root_cell_ids`` (intersected with the data) > ``root_cell_type_label`` > the most
        frequent cell type with a warning. Deviations: umap-learn replaces uwot with a different
        RNG stream, ``n_centers`` counts principal nodes per partition, BH ``fdr`` replaces
        monocle3 ``q_value``, and unrooted disconnected partitions keep ``Inf`` pseudotime. No R
        runtime or monocle3 dependency.

        Method form of ``sctidy.trajectory.monocle3_trajectory.run_monocle3_trajectory`` applied to this object.

        Parameters
        ----------
        source : default None
            Raw nonnegative integer counts, ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported);
            tested for trajectory-associated genes. ``None`` picks the source registered as raw
            counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
            counts source (the object default from ``set_default_source`` chooses among several);
            it raises when there is none.
        cell_type_column : default None
            ``obs`` column of cell-type labels, used only to resolve the root. ``None`` uses the
            active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        root_cell_type_label : default None
            Label whose cells seed pseudotime; ignored when ``root_cell_ids`` is given.
        root_cell_ids : default None
            Cell IDs used as roots, intersected with ``obs_names``; no match is an error.
        umap_coordinates_file : default None
            Optional ``cell_id``/``UMAP_1``/``UMAP_2`` CSV replacing the computed UMAP and
            subsetting to shared cells; rejected with ``inplace=True``.
        n_dims : default 50
            PCA components; must be below both cells and retained genes.
        n_centers : default None
            Principal nodes per partition; ``None`` uses the R formula.
        n_neighbors : default 15
            UMAP neighbor count.
        k : default 20
            kNN count for clustering.
        resolution : default 0.001
            Leiden CPM resolution.
        graph_test_k : default 25
            Neighbor count for the principal-graph test.
        adjusted_p_value_cutoff : default 0.05
            BH ``fdr`` cutoff defining the ordering genes; in (0, 1].
        add_pseudotime : default True
            Keep ``obs['monocle3_pseudotime']``; ``False`` drops the column while
            ``uns['monocle3_ordering']`` keeps the values.
        random_seed : default 42
            Seed for PCA, UMAP, Leiden and principal-node initialization.
        inplace : default False
            If ``True``, edit and return ``data``; otherwise return a copy.
        overwrite : default False
            If ``True``, replace this workflow's existing ``obs``/``obsm``/``uns`` keys; otherwise
            their presence raises an error.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obs['monocle3_size_factor']``,
        ``obs['monocle3_clusters']``, ``obs['monocle3_partitions']``,
        ``obs['monocle3_pseudotime']`` (unless ``add_pseudotime=False``; recorded as the default
        pseudotime column, ``uns['sctidy']['defaults']['pseudotime']``),
        ``obsm['X_monocle3_pca']``, ``obsm['X_monocle3_umap']``, and ``uns`` entries
        ``monocle3_preprocessing``, ``monocle3_umap``, ``monocle3_clustering``, ``monocle3_graph``,
        ``monocle3_ordering`` and ``monocle3_trajectory`` (graph test table, ordering genes,
        parameters and schema version). With ``umap_coordinates_file`` the UMAP is
        ``obsm['X_umap']`` and the result is subset to the shared cells.

        Examples
        --------
        >>> obj = obj.run_monocle3_trajectory(source='layer:counts', cell_type_column='celltype', root_cell_type_label='stem')
        """
        from sctidy.trajectory.monocle3_trajectory import run_monocle3_trajectory
        result = run_monocle3_trajectory(
            self, source=source, cell_type_column=cell_type_column,
            root_cell_type_label=root_cell_type_label, root_cell_ids=root_cell_ids,
            umap_coordinates_file=umap_coordinates_file, n_dims=n_dims, n_centers=n_centers,
            n_neighbors=n_neighbors, k=k, resolution=resolution, graph_test_k=graph_test_k,
            adjusted_p_value_cutoff=adjusted_p_value_cutoff, add_pseudotime=add_pseudotime,
            random_seed=random_seed, inplace=inplace, overwrite=overwrite)
        return result

    @single_threaded
    def annotate_clusters(self, cluster_column, cluster_annotations, *,
                          annotation_column='cell_type', unmatched_value='original',
                          overwrite=True, inplace=False) -> 'sctidy_object':
        """Maps R-style cluster labels to cell-type labels and writes only ``annotation_column``.
        Numeric cluster IDs are matched as strings (integer-valued floats as integers); missing or
        empty cluster values use the reserved ``'unassigned'`` key if supplied; otherwise missing
        values stay missing and empty strings follow ``unmatched_value`` (kept as ``''`` when it is
        ``'original'``). Returns a new object unless ``inplace=True``.

        Method form of ``sctidy.annotation.manual_labels.annotate_clusters`` applied to this object.

        Parameters
        ----------
        cluster_column : required
            Existing ``obs`` column with cluster IDs; it is never overwritten.
        cluster_annotations : required
            Non-empty mapping of non-empty string cluster IDs to non-empty string labels; may
            include the key ``'unassigned'``.
        annotation_column : default 'cell_type'
            ``obs`` column to write; must differ from ``cluster_column``.
        unmatched_value : default 'original'
            Label for clusters absent from the mapping; ``'original'`` keeps the cluster ID, any
            other non-empty string is used as the label.
        overwrite : default True
            Python bool; if False, an existing ``annotation_column`` raises an error.
        inplace : default False
            Python bool; write into the input and return it instead of a copy.

        Returns
        -------
        Object of the input type (AnnData or ``sctidy_object``) with the annotation column added.

        Examples
        --------
        >>> obj = obj.annotate_clusters('seurat_louvain_res_0_5', {'0': 'T cells', '1': 'B cells', '2': 'Monocytes'}, annotation_column='cell_type')
        """
        from sctidy.annotation.manual_labels import annotate_clusters
        result = annotate_clusters(self, cluster_column, cluster_annotations,
                                   annotation_column=annotation_column,
                                   unmatched_value=unmatched_value, overwrite=overwrite,
                                   inplace=inplace)
        return result

    @single_threaded
    def run_infercnv(self, *, source=None, reference_column=None, reference_categories=None,
                     reference=None, lfc_clip=3, window_size=100, step=10, dynamic_threshold=1.5,
                     exclude_chromosomes=('chrX', 'chrY'), chunk_size=5000, key_added='cnv',
                     calculate_gene_values=False, n_jobs=1, overwrite=False,
                     inplace=False) -> 'sctidy_object':
        """Infers CNV profiles by smoothing expression (expected log-normalised) along the genome
        relative to a reference. Requires ``chromosome``, ``start``, ``end`` columns in the
        selected source's var table; only ``chr*`` chromosomes other than ``chrM`` are smoothed,
        and no annotation is downloaded. Writes ``obsm['X_<key_added>']`` (cells x windows CSR),
        ``uns[key_added]['chr_pos']`` and optionally ``layers['<key_added>_gene_values']``.

        Method form of ``sctidy.annotation.cnv.run_infercnv`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite real values. ``None`` picks the one
            source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        reference_column : default None
            ``obs`` column marking normal reference cells (upstream ``reference_key``); given
            together with ``reference_categories``.
        reference_categories : default None
            Category or sequence of categories of ``reference_column`` used as reference (upstream
            ``reference_cat``).
        reference : default None
            Explicit reference expression of shape ``(n_genes,)`` or ``(k, n_genes)`` on the source
            feature axis; exclusive with ``reference_column``. With no reference the mean of all
            cells is used (with upstream's warning).
        lfc_clip : default 3
            Positive value at which log fold changes are clipped.
        window_size : default 100
            Number of genes in the running window.
        step : default 10
            Compute every n-th running window (1 computes all).
        dynamic_threshold : default 1.5
            Values whose absolute value is below ``dynamic_threshold * SD`` of the smoothed
            expression are set to 0, computed per cell chunk; ``None`` disables this step.
        exclude_chromosomes : default ('chrX', 'chrY')
            Sequence of chromosome names to exclude, or ``None``.
        chunk_size : default 5000
            Cells per chunk (upstream ``chunksize``); results depend on it through the per-chunk
            threshold.
        key_added : default 'cnv'
            Lowercase snake_case output family name.
        calculate_gene_values : default False
            Bool; also write per-gene CNV values (NaN for genes outside any window); with
            ``source='raw'`` requires ``raw.var_names == var_names``.
        n_jobs : default 1
            Only ``1`` is supported in this release.
        overwrite : default False
            Bool; replace an existing output family of ``key_added``.
        inplace : default False
            Bool; modify and return the input.

        Returns
        -------
        Object of the input type with the CNV outputs.

        Examples
        --------
        >>> obj = obj.run_infercnv(source='layer:lognorm', reference_column='celltype', reference_categories=['T cells', 'B cells'])
        """
        from sctidy.annotation.cnv import run_infercnv
        result = run_infercnv(
            self, source=source, reference_column=reference_column,
            reference_categories=reference_categories, reference=reference, lfc_clip=lfc_clip,
            window_size=window_size, step=step, dynamic_threshold=dynamic_threshold,
            exclude_chromosomes=exclude_chromosomes, chunk_size=chunk_size, key_added=key_added,
            calculate_gene_values=calculate_gene_values, n_jobs=n_jobs, overwrite=overwrite,
            inplace=inplace)
        return result

    @single_threaded
    def score_cnv(self, *, groupby=None, reduction='cnv', key_added='cnv_score', overwrite=False,
                  inplace=False) -> 'sctidy_object':
        """Per-group CNV score (mean absolute CNV value of each group, infercnvpy ``cnv_score``),
        written to every cell of the group in ``obs[key_added]`` (float64).

        Method form of ``sctidy.annotation.cnv.score_cnv`` applied to this object.

        Parameters
        ----------
        groupby : default None
            ``obs`` column with groups (no missing values). ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        reduction : default 'cnv'
            Name of the CNV matrix ``obsm['X_<reduction>']``.
        key_added : default 'cnv_score'
            Lowercase snake_case output ``obs`` column; must differ from ``groupby``.
        overwrite : default False
            Bool; replace an existing ``key_added`` column.
        inplace : default False
            Bool; modify and return the input.

        Returns
        -------
        Object of the input type with ``obs[key_added]``.

        Examples
        --------
        >>> obj = obj.score_cnv(groupby='seurat_louvain_res_0_5')
        """
        from sctidy.annotation.cnv import score_cnv
        result = score_cnv(self, groupby=groupby, reduction=reduction, key_added=key_added,
                           overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def score_ithgex(self, *, groupby=None, source=None, key_added='ithgex', overwrite=False,
                     inplace=False) -> 'sctidy_object':
        """Expression heterogeneity ITHGEX per group (infercnvpy ``ithgex``; Wu et al. 2021):
        interquartile range of all cell-cell Pearson correlations of the selected expression within
        each group. Each group is densified and a cells x cells correlation matrix is formed;
        groups with fewer than two cells get NaN.

        Method form of ``sctidy.annotation.cnv.score_ithgex`` applied to this object.

        Parameters
        ----------
        groupby : default None
            ``obs`` column with groups (no missing values). ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite real values. ``None`` picks the one
            source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        key_added : default 'ithgex'
            Lowercase snake_case output ``obs`` column; must differ from ``groupby``.
        overwrite : default False
            Bool; replace an existing ``key_added`` column.
        inplace : default False
            Bool; modify and return the input.

        Returns
        -------
        Object of the input type with ``obs[key_added]`` (float64).

        Examples
        --------
        >>> obj = obj.score_ithgex(groupby='sample', source='layer:lognorm')
        """
        from sctidy.annotation.cnv import score_ithgex
        result = score_ithgex(self, groupby=groupby, source=source, key_added=key_added,
                              overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def score_ithcna(self, *, groupby=None, reduction='cnv', key_added='ithcna', overwrite=False,
                     inplace=False) -> 'sctidy_object':
        """CNV heterogeneity ITHCNA per group (infercnvpy ``ithcna``; Wu et al. 2021): interquartile
        range of all cell-cell Pearson correlations of the CNV profiles within each group. Groups
        with fewer than two cells get NaN.

        Method form of ``sctidy.annotation.cnv.score_ithcna`` applied to this object.

        Parameters
        ----------
        groupby : default None
            ``obs`` column with groups (no missing values). ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        reduction : default 'cnv'
            Name of the CNV matrix ``obsm['X_<reduction>']``.
        key_added : default 'ithcna'
            Lowercase snake_case output ``obs`` column; must differ from ``groupby``.
        overwrite : default False
            Bool; replace an existing ``key_added`` column.
        inplace : default False
            Bool; modify and return the input.

        Returns
        -------
        Object of the input type with ``obs[key_added]`` (float64).

        Examples
        --------
        >>> obj = obj.score_ithcna(groupby='sample')
        """
        from sctidy.annotation.cnv import score_ithcna
        result = score_ithcna(self, groupby=groupby, reduction=reduction, key_added=key_added,
                              overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def run_fastmnn(self, *, batch_column, source=None, reduction=None, features=None, k=20,
                    prop_k=None, cos_norm=True, n_dist=3, n_comps=50, weights=None,
                    merge_order=None, auto_merge=False, min_batch_skip=0, correct_all=False,
                    get_variance=False, nn_method='kmknn', key_added='X_fastmnn',
                    overwrite=False, inplace=False,
                    max_dense_bytes=4294967296) -> 'sctidy_object':
        """batchelor 1.30.0 ``fastMNN(x, batch)`` on log-expression (``source``), or ``reducedMNN`` on
        an existing embedding (``reduction``, no cosine normalisation or PCA). Batches follow R
        ``factor(batch)`` order and are merged progressively unless ``merge_order`` or
        ``auto_merge`` is set. Parameters are the snake_case batchelor arguments with batchelor
        defaults; the low-rank ``reconstructed`` assay is not materialised and nothing is saved.

        Method form of ``sctidy.integration.fastmnn.run_fastmnn`` applied to this object.

        Parameters
        ----------
        batch_column : required
            Existing obs column (R ``batch``); every batch needs at least two cells.
        source : default None
            Log-expression matrix (``'X'``, ``'raw'`` or ``'layer:<key>'``, R ``logcounts``), never
            counts. Give exactly one of ``source`` and ``reduction``.
        reduction : default None
            Existing embedding name (e.g. ``'pca'``) corrected directly with ``reducedMNN``.
        features : default None
            Unique ordered genes (at least two) present in ``source`` (R ``subset.row``); ``None``
            uses bool ``var['highly_variable']``. Source mode only.
        k : default 20
            Positive integer number of nearest neighbours for MNN pairs (R ``k``).
        prop_k : default None
            ``None`` or a proportion in (0, 1] of each batch's size used to choose k (R
            ``prop.k``).
        cos_norm : default True
            Bool; cosine-normalise expression before PCA (R ``cos.norm``). Source mode only.
        n_dist : default 3
            Positive real; tricube bandwidth multiplier on the distance to neighbour
            ``ceiling(k/2)`` (R ``n_dist``).
        n_comps : default 50
            Positive integer number of PCs (R ``d``). Source mode only.
        weights : default None
            ``None`` (equal), ``False`` (cell counts), a mapping/Series batch label -> weight, or a
            nested list tree of labels (R ``weights``). Source mode only.
        merge_order : default None
            Batch labels giving the merge order; nested lists form a tree. Cannot be combined with
            ``auto_merge``.
        auto_merge : default False
            Bool; merge the batch pair with most MNN pairs first (R ``auto.merge``).
        min_batch_skip : default 0
            Nonnegative real; merges whose batch-effect magnitude is below it are skipped. ``None``
            disables the check (R ``NA``).
        correct_all : default False
            Bool; also fill rotation rows for genes not in ``features`` (R ``correct.all``). Source
            mode only.
        get_variance : default False
            Bool; record PCA variance explained and total (R ``get.variance``). Source mode only.
        nn_method : default 'kmknn'
            ``'kmknn'`` or ``'exhaustive'`` (R ``BNPARAM``); they differ only among exactly tied
            neighbour distances.
        key_added : default 'X_fastmnn'
            Output obsm key; nonblank, no whitespace or slash, and different from the corrected
            reduction.
        overwrite : default False
            Allow replacing existing outputs.
        inplace : default False
            Modify and return ``data`` instead of an independent copy.
        max_dense_bytes : default 4294967296
            Positive integer memory budget checked before dense matrices are materialised (source
            mode).

        Returns
        -------
        Object of the input type with the corrected embedding in ``obsm[key_added]``, the rotation
        in ``varm[key_added + '_rotation']`` (source mode; stored in the record for
        ``source='raw'``), and a record under
        ``uns['sctidy']['integration']['run_fastmnn'][key_added]`` (parameters, batch and merge
        order, MNN pairs, lost variance); the corrected embedding becomes the default reduction
        (``uns['sctidy']['defaults']['reduction']``).

        Examples
        --------
        >>> obj = obj.run_fastmnn(batch_column='sample', source='layer:lognorm', k=20, n_comps=50)
        """
        from sctidy.integration.fastmnn import run_fastmnn
        result = run_fastmnn(
            self, batch_column=batch_column, source=source, reduction=reduction,
            features=features, k=k, prop_k=prop_k, cos_norm=cos_norm, n_dist=n_dist,
            n_comps=n_comps, weights=weights, merge_order=merge_order, auto_merge=auto_merge,
            min_batch_skip=min_batch_skip, correct_all=correct_all, get_variance=get_variance,
            nn_method=nn_method, key_added=key_added, overwrite=overwrite, inplace=inplace,
            max_dense_bytes=max_dense_bytes)
        return result

    @single_threaded
    def build_milo_nhoods(self, *, neighbors_key=None, reduction=None, prop=0.1, random_seed=0,
                          key_added='nhoods', overwrite=False, inplace=False) -> 'sctidy_object':
        """Defines Milo neighbourhoods on an existing kNN graph (pertpy ``make_nhoods``): samples a
        fraction of cells as candidate index cells, refines each to the neighbour closest to the
        median position of its graph neighbours in ``reduction``, and defines each neighbourhood as
        the index cell plus its graph neighbours. By default returns a new object; the input is not
        modified.

        Method form of ``sctidy.stats.milo.build_milo_nhoods`` applied to this object.

        Parameters
        ----------
        neighbors_key : default None
            ``uns`` key of the neighbours result (e.g. ``'neighbors'``); its distance and
            connectivity graphs are used and every cell needs at least one neighbour. ``None`` uses
            the one neighbors graph built by ``build_neighbors(route='scanpy')`` (``uns[<key>]``
            with ``sctidy_kind`` ``'neighbors'`` and both ``obsp`` graphs present) and raises when
            the object holds none or several; Seurat SNN graphs are not considered.
        reduction : default None
            Reduction used for refinement (``'pca'`` reads ``obsm['X_pca']``); ``None`` uses the
            neighbours' recorded ``use_rep``. An explicit value must match the recorded one. All
            columns are used.
        prop : default 0.1
            Fraction in (0, 1] of cells sampled as candidates (``round(n_obs * prop)`` cells).
        random_seed : default 0
            Non-negative integer seed for the index-cell sampling.
        key_added : default 'nhoods'
            Lowercase snake_case storage key; must differ from ``obs`` columns and
            ``neighbors_key``.
        overwrite : default False
            Bool; replace existing outputs under ``key_added``.
        inplace : default False
            Bool; write into ``data`` and return it (views rejected).

        Returns
        -------
        AnnData or ``sctidy_object`` (same type) with ``obsm[key_added]`` (CSR cells x
        neighbourhoods membership), bool ``obs['<key_added>_index_cell']`` and
        ``obs['<key_added>_sampled_cell']``, float ``obs['<key_added>_kth_distance']`` (NaN for
        non-index cells) and parameters in ``uns[key_added]``.

        Examples
        --------
        >>> obj = obj.build_milo_nhoods(neighbors_key='neighbors', reduction='pca', prop=0.1)
        """
        from sctidy.stats.milo import build_milo_nhoods
        result = build_milo_nhoods(self, neighbors_key=neighbors_key, reduction=reduction,
                                   prop=prop, random_seed=random_seed, key_added=key_added,
                                   overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def add_qc_metrics(self, *, source=None, species=None, mitochondrial_column='pct_mt',
                       hemoglobin_column='pct_hb', ribosomal_column='pct_rb',
                       preserve_existing_mitochondrial=False, overwrite=True,
                       inplace=False) -> 'sctidy_object':
        """Computes mitochondrial, haemoglobin and ribosomal percentages (0-100) from case-sensitive
        gene-name patterns on an explicit counts source, as used by the R helper scripts; feature
        flags from ``annotate_sc_features`` are not used. Human patterns are ``^MT-``, ``^HB[^P]``,
        ``^RP[SL]``; mouse patterns are ``^mt-``, ``^Hb[^p]``, ``^Rp[sl]``. Zero-total cells get
        NaN.

        Method form of ``sctidy.qc.metrics.add_qc_metrics`` applied to this object.

        Parameters
        ----------
        source : default None
            Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite nonnegative integer
            values. ``None`` picks the source registered as raw counts in
            ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none.
        species : default None
            ``'human'`` or ``'mouse'``; selects the gene-name patterns. ``None`` uses the species
            recorded on the object (or its Ensembl gene IDs) and raises when it is unknown.
        mitochondrial_column : default 'pct_mt'
            Obs column for the mitochondrial percentage. Output column names must be unique and
            cannot be ``obs_id``.
        hemoglobin_column : default 'pct_hb'
            Obs column for the haemoglobin percentage.
        ribosomal_column : default 'pct_rb'
            Obs column for the ribosomal percentage.
        preserve_existing_mitochondrial : default False
            Python bool. When ``True`` and ``mitochondrial_column`` already exists, that column is
            kept and only the other two are computed (the existing values must already be
            percentages).
        overwrite : default True
            Python bool. When ``False``, an error is raised if any column that would be written
            already exists. Output columns can never replace the active identity column.
        inplace : default False
            Python bool. ``True`` replaces the input's ``obs`` and returns the input.

        Returns
        -------
        Same type as ``data`` with the percentage columns added to ``obs``.

        Examples
        --------
        >>> obj = obj.add_qc_metrics(source='layer:counts', species='human')
        """
        from sctidy.qc.metrics import add_qc_metrics
        result = add_qc_metrics(self, source=source, species=species,
                                mitochondrial_column=mitochondrial_column,
                                hemoglobin_column=hemoglobin_column,
                                ribosomal_column=ribosomal_column,
                                preserve_existing_mitochondrial=preserve_existing_mitochondrial,
                                overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def run_singler(self, reference, *, label_column, source=None, reference_source=None, groupby=None,
                    de_method='classic', de_n=None, quantile=0.8, fine_tune=True,
                    tune_threshold=0.05, prune=True, aggr_ref=False, features=None,
                    return_type='query', key_added='singler', overwrite=False, inplace=False,
                    max_dense_bytes=268435456):
        """Annotates query cells (or query groups) with one labelled reference as ``SingleR(...,
        de.method = "classic")`` does: Spearman scores on the marker union, per-label quantile,
        optional fine-tuning and pruning. In query mode writes obs ``<key>_labels``,
        ``<key>_pruned_labels`` (if ``prune``), ``<key>_delta_next``, obsm ``<key>_scores`` and a
        record in ``uns['sctidy']['annotation']['run_singler'][key]``. Inputs are not modified
        unless ``inplace=True``.

        Method form of ``sctidy.annotation.singler.run_singler`` applied to this object.

        Parameters
        ----------
        reference : required
            Reference AnnData or ``sctidy_object`` (in memory).
        label_column : required
            Reference ``obs`` column with labels; reference cells with missing labels are dropped,
            as in R.
        source : default None
            Query log-expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks for the
            query the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        reference_source : default None
            Reference log-expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks, on
            the reference object, the one source registered as natural-log1p normalized in its
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the reference's default (``set_default_source``) chooses, otherwise it
            raises, as it does when there is none.
        groupby : default None
            Optional query ``obs`` column used as R ``clusters``: expression is summed per group,
            each group is annotated once and cells receive their group's result.
        de_method : default 'classic'
            ``'classic'`` (median differences, ``getClassicMarkers``) or ``'wilcox'`` (pairwise AUC
            > 0.5, scrapper ``scoreMarkers``); ``'t'`` raises ``NotImplementedError``.
        de_n : default None
            Markers per label pair (non-negative integer); ``None`` uses ``round(500 *
            (2/3)^log2(n_labels))`` for ``'classic'`` and 10 for ``'wilcox'``.
        quantile : default 0.8
            Real in [0, 1]; quantile of the per-reference-cell correlations used as each label's
            score.
        fine_tune : default True
            Bool; run SingleR fine-tuning.
        tune_threshold : default 0.05
            Finite real; labels within this distance of the top score stay in use during
            fine-tuning.
        prune : default True
            Bool; compute pruned labels (cells with outlying low delta set to NA).
        aggr_ref : default False
            Only ``False`` is supported; ``True`` raises ``NotImplementedError``.
        features : default None
            R ``restrict``; only ``None`` is supported in this release.
        return_type : default 'query'
            ``'query'``, ``'predictions'`` or ``'both'``.
        key_added : default 'singler'
            Non-blank key without whitespace or ``/`` used to name outputs.
        overwrite : default False
            Bool; required to replace existing outputs with the same key.
        inplace : default False
            Bool; write into ``data`` (not allowed with ``return_type='predictions'``).
        max_dense_bytes : default 268435456
            Positive integer bounding dense marker matrices before they are built.

        Returns
        -------
        Query object of the input type (``'query'``); a ``DataFrame`` (rows = cells, or groups with
        ``groupby``) with ``labels``, ``pruned_labels`` (if ``prune``), ``delta_next`` and
        ``scores.<label>`` (``'predictions'``); or ``dict`` ``{'query', 'predictions'}``
        (``'both'``).

        Examples
        --------
        >>> obj = obj.run_singler(ref, label_column='celltype', source='layer:lognorm', reference_source='layer:lognorm', groupby='seurat_louvain_res_0_5')
        """
        from sctidy.annotation.singler import run_singler
        result = run_singler(
            self, reference, label_column=label_column, source=source,
            reference_source=reference_source, groupby=groupby, de_method=de_method, de_n=de_n,
            quantile=quantile, fine_tune=fine_tune, tune_threshold=tune_threshold, prune=prune,
            aggr_ref=aggr_ref, features=features, return_type=return_type, key_added=key_added,
            overwrite=overwrite, inplace=inplace, max_dense_bytes=max_dense_bytes)
        return result

    @single_threaded
    def run_metaneighbor(self, *, study_column, label_column, source=None, features=None,
                         fast_version=True, one_vs_best=False, symmetric_output=True,
                         node_degree_normalization=True, top_hits_threshold=0.95,
                         max_dense_bytes=4294967296):
        """Score how well each cell-type label replicates across studies (unsupervised
        MetaNeighbor, vendored pyMN). Returns one dict; this object is not modified.

        Method form of ``sctidy.annotation.metaneighbor.run_metaneighbor`` applied to this object.

        Parameters
        ----------
        study_column : required
            ``obs`` column of nonblank string study IDs (at least two studies; ``'|'`` not allowed,
            it separates study and label in the output).
        label_column : required
            ``obs`` column of nonblank string cell-type labels, compared across studies.
        source : default None
            Expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` takes the registered raw
            counts (``'layer:counts'``, else ``X``). MetaNeighborUS ranks the features within each
            cell, so any per-cell monotone normalization gives the same AUROCs; the source matters
            for the variable-gene step (``features=None``), which upstream runs on the matrix it is
            given.
        features : default None
            ``None`` selects features with pyMN ``variableGenes`` (top quartile of variance within
            each of 10 median-expression bins, in every study, then the intersection). Otherwise a
            boolean ``var`` column name or a list of feature IDs of the source axis (all must
            exist). At least three features are needed; upstream warns below five.
        fast_version : default True
            Bool. ``True`` runs the vectorized approximation (cell-to-centroid correlations; cells
            constant over the features are dropped by upstream). ``False`` builds the exact
            cell-by-cell Spearman network, quadratic in the number of cells. Upstream defaults to
            ``False``; scTidy defaults to the version that scales and allows ``one_vs_best``.
        one_vs_best : default False
            Bool; also compute one-vs-best AUROCs (each train group against its best and second
            best test groups only; other entries are NaN). Needs ``fast_version=True``.
        symmetric_output : default True
            Bool; average the AUROC matrix with its transpose. ``False`` keeps test groups as rows
            and train groups as columns.
        node_degree_normalization : default True
            Bool; normalize votes by node degree, as upstream.
        top_hits_threshold : default 0.95
            Real in [0, 1]; ``topHits`` keeps the best cross-study pairs with AUROC at or above it.
        max_dense_bytes : default 4294967296
            Positive integer bounding the estimated dense working memory before it is allocated.

        Returns
        -------
        ``dict`` with ``'auroc'`` (``DataFrame`` of ``study|label`` groups, one-vs-all AUROCs),
        ``'auroc_one_vs_best'`` (``DataFrame`` or ``None`` when ``one_vs_best=False``),
        ``'top_hits'`` (``DataFrame`` with ``group_1``, ``group_2``, ``study_1``, ``label_1``,
        ``study_2``, ``label_2``, ``mean_auroc`` (rounded to 2 decimals as upstream) and
        ``match_type`` (``'Reciprocal_top_hit'`` or ``'Above_<threshold>'``)), ``'features'``
        (feature IDs used), ``'parameters'`` and ``'diagnostics'`` (``group_sizes`` table, cell and
        feature counts, cells constant over the features, the dense-memory estimate and the
        backend).

        Examples
        --------
        >>> mn = obj.run_metaneighbor(study_column='dataset', label_column='cell_type')
        """
        from sctidy.annotation.metaneighbor import run_metaneighbor
        return run_metaneighbor(
            self, study_column=study_column, label_column=label_column, source=source,
            features=features, fast_version=fast_version, one_vs_best=one_vs_best,
            symmetric_output=symmetric_output,
            node_degree_normalization=node_degree_normalization,
            top_hits_threshold=top_hits_threshold, max_dense_bytes=max_dense_bytes)

    @single_threaded
    def train_celltypist(self, *, label_column, source=None, features=None, check_expression=True,
                         with_mean=True, C=1.0, solver=None, max_iter=None, use_SGD=False,
                         alpha=0.0001, mini_batch=False, batch_number=100, batch_size=1000,
                         n_epochs=10, balance_cell_type=False, feature_selection=False,
                         top_genes=300, random_state=0, n_jobs=None, details='',
                         max_dense_bytes=4294967296):
        """Train a CellTypist model on this labelled reference (vendored CellTypist 1.7.1).
        Returns the model; this object is not modified.

        Method form of ``sctidy.annotation.celltypist.train_celltypist`` applied to this object.

        Parameters
        ----------
        label_column : required
            Reference ``obs`` column with labels (strings or integers); cells with missing labels
            are dropped. At least two labels are needed.
        source : default None
            Reference log1p CP10k expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None``
            picks the one source registered as natural-log1p normalized (``'layer:lognorm'`` after
            ``normalize_log1p``).
        features : default None
            ``None`` uses all genes of the source. Otherwise a boolean ``var`` column name or a
            list of gene IDs (all must exist), for example highly variable genes; the expression
            check below is still run on all genes.
        check_expression : default True
            Bool; require every cell's ``sum(expm1(x))`` over all genes to be 10000 +/- 1 (upstream
            checks the first cell only).
        with_mean : default True
            Bool; center genes when scaling. Centering densifies a sparse matrix (see
            ``max_dense_bytes``); ``False`` keeps it sparse.
        C : default 1.0
            Positive real; inverse L2 regularization strength of the logistic regression.
        solver : default None
            Logistic regression solver; ``None`` uses ``'sag'`` above 50000 cells, else
            ``'lbfgs'``.
        max_iter : default None
            Positive integer; ``None`` uses 1000, 500 or 200 for <50k, <500k or more cells.
        use_SGD : default False
            Bool; fit an SGD logistic classifier instead.
        alpha : default 0.0001
            Positive real; L2 strength of the SGD classifier.
        mini_batch : default False
            Bool; mini-batch SGD (with ``use_SGD=True``).
        batch_number : default 100
            Positive integer; batches per epoch in mini-batch SGD.
        batch_size : default 1000
            Positive integer; cells per batch in mini-batch SGD.
        n_epochs : default 10
            Positive integer; epochs of mini-batch SGD.
        balance_cell_type : default False
            Bool; sample rare labels more often in mini-batch SGD.
        feature_selection : default False
            Bool; two-pass training: an SGD fit picks the ``top_genes`` genes with the largest
            absolute coefficients per label, then the final model is fitted on their union.
        top_genes : default 300
            Positive integer; genes kept per label in feature selection.
        random_state : default 0
            Integer seed passed to scikit-learn (``sag``/``saga``/SGD) and used for upstream's
            mini-batch sampling, which draws from NumPy's global RNG (seeded and restored around
            the call). ``None`` keeps upstream's unseeded behaviour.
        n_jobs : default None
            scikit-learn ``n_jobs`` for the one-vs-rest fits; ``None`` is one job.
        details : default ''
            Free-text model description stored in ``model.description['details']``.
        max_dense_bytes : default 4294967296
            Positive integer bounding the dense training matrix (and its scaled copy) before it is
            built.

        Returns
        -------
        ``celltypist.models.Model`` (vendored class): ``model.cell_types``, ``model.features``,
        ``model.classifier`` (scikit-learn), ``model.scaler`` and ``model.description``.

        Examples
        --------
        >>> model = ref.train_celltypist(label_column='cell_type', source='layer:lognorm', features='highly_variable')
        """
        from sctidy.annotation.celltypist import train_celltypist
        return train_celltypist(
            self, label_column=label_column, source=source, features=features,
            check_expression=check_expression, with_mean=with_mean, C=C, solver=solver,
            max_iter=max_iter, use_SGD=use_SGD, alpha=alpha, mini_batch=mini_batch,
            batch_number=batch_number, batch_size=batch_size, n_epochs=n_epochs,
            balance_cell_type=balance_cell_type, feature_selection=feature_selection,
            top_genes=top_genes, random_state=random_state, n_jobs=n_jobs, details=details,
            max_dense_bytes=max_dense_bytes)

    @single_threaded
    def run_celltypist(self, model, *, source=None, mode='best match', p_threshold=0.5,
                       majority_voting=False, groupby=None, min_prop=0.0, return_type='query',
                       key_added='celltypist', overwrite=False, inplace=False):
        """Annotate cells with a CellTypist model (vendored CellTypist 1.7.1): labels, confidence,
        per-label probabilities and optional majority voting over clusters. In query mode writes
        obs ``<key>_labels``, ``<key>_conf_score`` (and ``<key>_over_clustering``,
        ``<key>_majority_voting``), obsm ``<key>_probabilities`` and a record in
        ``uns['sctidy']['annotation']['run_celltypist'][key]``. This object is not modified
        unless ``inplace=True``.

        Method form of ``sctidy.annotation.celltypist.run_celltypist`` applied to this object.

        Parameters
        ----------
        model : required
            Model from ``train_celltypist`` (or an upstream CellTypist ``Model``), a path to a
            ``.pkl`` model, or a CellTypist built-in model name such as ``'Immune_All_Low.pkl'``,
            which is downloaded into ``~/.celltypist`` (or ``$CELLTYPIST_FOLDER``) on first use.
            The caller's model object is not changed.
        source : default None
            Query log1p CP10k expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks
            the one source registered as natural-log1p normalized. Values outside [0, 9.22] raise;
            cells whose ``sum(expm1(x))`` is not 10000 +/- 1 give a warning, as upstream does for
            its first cell.
        mode : default 'best match'
            ``'best match'`` or ``'prob match'`` (multi-label).
        p_threshold : default 0.5
            Real in (0, 1); probability threshold for ``'prob match'``.
        majority_voting : default False
            Bool; relabel each cluster with its most frequent predicted label. Skipped with a
            warning for 50 cells or fewer, as upstream does.
        groupby : default None
            Query ``obs`` column used as the clusters for majority voting; ``None`` runs upstream's
            over-clustering. Needs ``majority_voting=True``.
        min_prop : default 0.0
            Real in [0, 1]; a cluster whose top label covers a smaller fraction of its cells
            becomes ``'Heterogeneous'``.
        return_type : default 'query'
            ``'query'``, ``'predictions'`` or ``'both'``.
        key_added : default 'celltypist'
            Non-blank key without whitespace or ``/`` used to name outputs.
        overwrite : default False
            Bool; required to replace existing outputs with the same key.
        inplace : default False
            Bool; write into ``data`` (not allowed with ``return_type='predictions'``).

        Returns
        -------
        Query object of the input type (``'query'``) with obs ``<key>_labels``,
        ``<key>_conf_score`` (largest probability), ``<key>_over_clustering`` and
        ``<key>_majority_voting`` (with majority voting), obsm ``<key>_probabilities`` (cells x
        labels) and ``uns['sctidy']['annotation']['run_celltypist'][key]``; a ``DataFrame`` (rows =
        cells) with ``labels``, ``conf_score``, ``over_clustering``/``majority_voting`` and
        ``prob.<label>`` (``'predictions'``); or ``dict`` ``{'query', 'predictions'}``
        (``'both'``).

        Examples
        --------
        >>> obj = obj.run_celltypist(model, source='layer:lognorm', majority_voting=True, groupby='seurat_leiden_res_2')
        """
        from sctidy.annotation.celltypist import run_celltypist
        return run_celltypist(
            self, model, source=source, mode=mode, p_threshold=p_threshold,
            majority_voting=majority_voting, groupby=groupby, min_prop=min_prop,
            return_type=return_type, key_added=key_added, overwrite=overwrite, inplace=inplace)

    def consensus_labels(self, columns, *, hierarchy, min_agree=None, abstain=None,
                         return_type='query', key_added='consensus', overwrite=False, inplace=False):
        """Combine several label predictions into one label using a label hierarchy.

        Method form of ``sctidy.annotation.consensus.consensus_labels`` applied to this object.

        Parameters
        ----------
        columns : required
            Sequence of at least two distinct ``obs`` column names holding predicted labels (for
            example ``['singler_labels', 'celltypist_labels', 'transfer_predicted_id']``).
        hierarchy : required
            Label tree. Either a mapping ``label -> ancestors`` listed root first (the label itself
            may end the list or is appended), or a DataFrame with one column per level, coarse to
            fine, where each row is a path (missing values end a path early). Node names must be
            unique across the tree; every predicted label must be a node (any depth).
        min_agree : default None
            ``None`` (all non-missing predictions must support the result) or a positive integer
            number of predictions that must support it.
        abstain : default None
            Optional sequence of labels treated as no prediction (for example ``['Unassigned']``),
            in addition to missing values.
        return_type : default 'query'
            ``'query'``, ``'predictions'`` or ``'both'``.
        key_added : default 'consensus'
            Non-blank key without whitespace or ``/`` used to name outputs.
        overwrite : default False
            Bool; required to replace existing outputs with the same key.
        inplace : default False
            Bool; write into ``data`` (not allowed with ``return_type='predictions'``).

        Returns
        -------
        Object of the input type (``'query'``) with obs ``<key>_label`` (consensus node, NaN for
        ``'conflict'``/``'none'``), ``<key>_status`` (``'agree'``, ``'majority'``, ``'ancestor'``,
        ``'conflict'``, ``'none'``), ``<key>_n_agree`` (predictions supporting the label),
        ``<key>_n_voters`` (non-missing predictions) and ``<key>_depth`` (depth of the label, 1 =
        top level, 0 without a label), plus
        ``uns['sctidy']['annotation']['consensus_labels'][key]``; a ``DataFrame`` (rows = cells)
        with ``label``, ``status``, ``n_agree``, ``n_voters`` and ``depth`` (``'predictions'``); or
        ``dict`` ``{'query', 'predictions'}`` (``'both'``).

        Examples
        --------
        >>> obj = obj.consensus_labels(['singler_labels', 'celltypist_labels'], hierarchy=tree)
        """
        from sctidy.annotation.consensus import consensus_labels
        return consensus_labels(
            self, columns, hierarchy=hierarchy, min_agree=min_agree, abstain=abstain,
            return_type=return_type, key_added=key_added, overwrite=overwrite, inplace=inplace)

    def estimate_maturity(self, *, signatures=None, reference=None,
                          source=None, sample_column=None, cell_type_column=None,
                          reference_source=None, reference_age_column=None, reference_donor_column=None,
                          reference_batch_column=None, reference_cell_type_column=None, cell_type_map=None,
                          celltypes=None,
                          level='cell_type', condition=None,
                          age_unit='days', exclude_genes='default', min_cells=20,
                          min_reference_cells=None, min_coverage=0.5,
                          n_bootstrap=200, random_seed=0, key_added='maturity', overwrite=False,
                          markers=None, mapping_reason=None, similarity=None, support=None,
                          lodo=None, sensitivity_exclude=None):
        """Maturity index and developmental age of this object's samples from gene signatures
        and/or an aged reference (pseudobulk per sample x cell type).

        Method form of ``sctidy.stats.maturity.estimate_maturity`` applied to this object; the
        object is not modified (the result's ``'query'`` is a new object). The index is a UCell
        z-score contrast of the signature stages; with a reference, a per-cell-type elastic-net
        clock gives the age, with a leave-one-dataset-out conformal interval.

        Parameters
        ----------
        signatures : default None
            ``{stage: genes}``, UCell-style ``{name: ['A+', 'B-']}``, ``{cell_type: {stage:
            genes}}`` or a table with ``gene`` and ``stage`` (optional ``sign``, ``cell_type``,
            ``stage_value``), such as the ``signatures`` table of an earlier result. Ensembl
            versions are removed.
        reference : default None
            Reference ``AnnData`` or ``sctidy_object`` with counts and donor ages, or a reference
            bundle returned by ``read_reference`` (its ``'support'``/``'lodo'`` tables are used
            when ``support``/``lodo`` are ``None`` and ``similarity`` is given). A pseudobulk
            reference from ``build_maturity_reference`` or ``read_reference`` is accepted directly:
            its ``obs['n_cells']`` gives each unit's cell count for
            ``min_cells``/``min_reference_cells``, and a standard reference fills unset
            ``reference_cell_type_column``, ``reference_donor_column``, ``reference_age_column``
            and ``reference_batch_column`` with ``'cell_type'``, ``'donor'``, ``'age'`` and
            ``'dataset'`` when those obs columns exist. At least one of ``signatures`` and
            ``reference`` is required.
        source : default None
            Query counts (``'X'``, ``'raw'``, ``'layer:<key>'``); ``None`` takes the registered
            counts source.
        sample_column : default None
            Query obs column of samples; ``None`` treats all cells as one sample.
        cell_type_column : default None
            Query obs column of cell types; ``None`` treats all cells as one type. Cells with a
            missing type are ignored, except in ``level='sample'`` units (``'both'`` uses the cells
            retained at the cell-type level).
        reference_source : default None
            Reference counts, as ``source``.
        reference_age_column : default None
            Reference obs column of donor ages (numbers, or week+day strings such as ``'12+3'``);
            required with a plain ``reference``; ``None`` uses ``'age'`` when the reference carries
            a standard reference record and has that obs column.
        reference_donor_column : default None
            Reference obs column of donors; required with a plain ``reference``; ``None`` uses
            ``'donor'`` for a standard reference with that obs column.
        reference_batch_column : default None
            Reference obs column of datasets: cross-validation folds, validation and
            ``reference_rho``; ``None`` uses ``'dataset'`` for a standard reference with that obs
            column.
        reference_cell_type_column : default None
            Reference obs column of cell types; set together with ``cell_type_column``. ``None``
            uses ``'cell_type'`` for a standard reference with that obs column.
        cell_type_map : default None
            ``{query cell type: reference cell type}``; unlisted types keep their name.
        celltypes : default None
            Optional nonempty sequence of unique strings; keep only query cells whose
            ``cell_type_column`` label is in this sequence (applies to both levels); unknown labels
            raise ``ValueError``. Needs ``cell_type_column``.
        level : default 'cell_type'
            Units to fit: ``'cell_type'`` (query sample x cell type and reference donor x cell
            type), ``'sample'`` (one unit per query sample and per reference donor, all cell types
            summed, ``cell_type`` is ``'all'``; signatures naming a cell type raise unless general
            or ``'all'``), or ``'both'`` (the cell-type result plus ``'sample_level'``; the
            whole-sample clock and the ``sensitivity`` refit use the cells retained at the
            cell-type level). The whole-sample age reflects cell composition as well as the
            maturity of each cell type, so read it beside the cell-type ages; ``sample_level`` is a
            fitted clock, not an average of cell-type ages.
        condition : default None
            Sample-level experimental condition labels for the returned tables and ``summary`` (it
            does not affect the clocks): ``None`` uses the sample ids, a ``Mapping`` or
            ``pandas.Series`` maps sample ids to labels (missing samples raise ``KeyError``), or an
            obs column name whose values are unique and non-missing within each sample (otherwise
            ``ValueError``).
        age_unit : default 'days'
            Unit of the ages (``'days'`` or ``'weeks'`` for week+day strings).
        exclude_genes : default 'default'
            Genes never used as clock features: ``'default'`` (sex-linked, mitochondrial,
            ribosomal, cell-cycle and ``MATURITY_STRESS_GENES``), ``None`` or a list of IDs.
        min_cells : default 20
            Minimum cells per query unit (reference units use ``min_reference_cells``).
        min_reference_cells : default None
            Minimum cells per reference unit; ``None`` uses ``min_cells``.
        min_coverage : default 0.5
            Minimum fraction of each signature stage's genes present; lower raises (harmonise IDs,
            e.g. with ``update_gene_symbols``).
        n_bootstrap : default 200
            Random gene sets per signature set for the index z-scores.
        random_seed : default 0
            Seed for the random gene sets.
        key_added : default 'maturity'
            Prefix of the obs columns of ``query`` and key in ``uns['sctidy']['maturity']``.
        overwrite : default False
            Bool. Replace existing results under ``key_added``.
        markers : default None
            ``{query cell type: [genes]}`` marker genes reported in ``'markers'``; needs
            ``similarity`` and a reference (not ``level='sample'``). Keys must be query cell types
            of ``similarity['query_profile']``.
        mapping_reason : default None
            ``{query cell type: reason}`` strings added to ``'mapping'``; needs ``similarity``.
            Keys must be query cell types of ``similarity['query_profile']``.
        similarity : default None
            The dict returned by ``estimate_reference_similarity`` (with ``similarity``,
            ``query_profile``, ``reference_profile`` and ``top_matches``); with it, ``'mapping'``
            is returned. Needs a reference and ``cell_type_column``/``reference_cell_type_column``
            (not ``level='sample'``).
        support : default None
            Reference support table (index reference cell type; ``'n_datasets'`` when present,
            otherwise ``'datasets_ge20'``) giving ``mapped_n_datasets`` in ``'mapping'``. ``None``
            uses the ``'support'`` entry of a reference bundle (with ``similarity`` and a level
            other than ``'sample'``).
        lodo : default None
            Leave-one-dataset-out table (index reference cell type; ``mae``, ``baseline_mae``,
            ``spearman``, ``confidence``) giving the ``lodo_*`` columns in ``'mapping'``. ``None``
            uses the ``'lodo'`` entry of a reference bundle (with ``similarity`` and a level other
            than ``'sample'``).
        sensitivity_exclude : default None
            Cell type names dropped in a whole-sample sensitivity refit returned under
            ``'sensitivity'`` (needs ``reference``, ``cell_type_map`` and ``level`` ``'sample'`` or
            ``'both'``; names must be keys of ``cell_type_map``).

        Returns
        -------
        dict with ``estimates`` (per query unit: counts, ``coverage``, ``score_<stage>``,
        ``index``, ``dominant_stage``; with a reference ``age``, ``age_low``, ``age_high``,
        ``extrapolated``, ``note``; trailing ``condition`` column: sample ids when
        ``condition=None``, otherwise the given labels), ``signatures`` (genes per cell type and
        stage with ``sign``, ``present``, clock ``weight``, ``reference_rho``; reusable as
        ``signatures=``), ``calibration`` (per cell type: reference units and ages, candidate and
        clock genes, penalty, ``mae``, ``baseline_mae``, ``median_error``, Spearman overall and
        within held-out datasets, interval half-width and scope), ``validation`` (held-out
        reference units), ``consistency`` (``pairs``, ``samples``: agreement of cell-type ages
        within each sample; ``None`` at ``level='sample'``), ``query`` (new object with
        ``<key>_index``, ``<key>_age``, ``<key>_age_low``, ``<key>_age_high`` in obs) and, for
        ``level='both'``, ``sample_level`` (a dict with the whole-sample ``estimates``,
        ``signatures``, ``calibration`` and ``validation``, plus ``level='sample'``; the ``query``
        object also gets ``<key>_sample_*`` obs columns). ``summary`` is a dict with
        ``by_cell_type`` (per query cell type across samples: ``n_units``, mean/sd/min/max age,
        mean/sd index), ``overall`` (whole-sample ages, one row per sample with ``condition``),
        ``by_condition`` (per condition x cell type: ``n_samples``, ``n_units``, age summary, mean
        index) and ``by_condition_overall`` (per condition, whole-sample clock: ``n_samples``,
        summed ``n_cells``, age summary, ``min_age_low``, ``max_age_high``, ``n_extrapolated``);
        all four are ``None`` without a reference, and ``overall``/``by_condition_overall`` are
        ``None`` at ``level='cell_type'``. After ``summary`` come ``mapping`` (one row per query
        cell type of ``similarity['query_profile']``: ``query_cell_type``, ``n_cells``,
        ``reference_cell_type``, ``mapping_reason``, ``top1_ref_type``, ``top1_score``,
        ``top2_ref_type``, ``top2_score``, ``mapped_rank``, ``mapped_score``,
        ``mapped_n_datasets``, ``lodo_confidence``, ``lodo_mae_days``, ``lodo_baseline_mae_days``,
        ``lodo_spearman``; ``None`` without ``similarity``), ``markers`` (one row per query cell
        type and gene of ``markers``: ``query_cell_type``, ``gene``, ``query_log1p_cpm``,
        ``top1_ref_type``, ``top1_ref_log1p_cpm``, ``mapped_ref_type``, ``mapped_ref_log1p_cpm``;
        ``None`` without ``markers``) and ``sensitivity`` (the ``sample_clock_sensitivity`` result
        with ``baseline`` this result; ``None`` without ``sensitivity_exclude``). Parts that do not
        apply are ``None``. The whole-sample age is a fitted clock, not an average of cell-type
        ages, and reflects cell composition as well as cell-type maturity. ``age_low`` and
        ``age_high`` use the 90% split-conformal quantile of absolute held-out errors; these bounds
        are neither standard errors nor independent confidence intervals. The ``beyond_intervals``
        flags and inverse-width weighted sample summaries are descriptive diagnostics only and do
        not establish statistical significance.

        Examples
        --------
        >>> maturity = organoids.estimate_maturity(reference=fetal, sample_column='sample', cell_type_column='cell_type', reference_age_column='pf_day', reference_donor_column='donor', reference_batch_column='dataset', reference_cell_type_column='cell_type')
        """
        from sctidy.stats.maturity import estimate_maturity
        return estimate_maturity(
            self, signatures=signatures, reference=reference, source=source,
            sample_column=sample_column, cell_type_column=cell_type_column,
            reference_source=reference_source, reference_age_column=reference_age_column,
            reference_donor_column=reference_donor_column, reference_batch_column=reference_batch_column,
            reference_cell_type_column=reference_cell_type_column, cell_type_map=cell_type_map,
            celltypes=celltypes,
            level=level, condition=condition,
            age_unit=age_unit, exclude_genes=exclude_genes, min_cells=min_cells,
            min_reference_cells=min_reference_cells,
            min_coverage=min_coverage, n_bootstrap=n_bootstrap, random_seed=random_seed,
            key_added=key_added, overwrite=overwrite, markers=markers,
            mapping_reason=mapping_reason, similarity=similarity, support=support, lodo=lodo,
            sensitivity_exclude=sensitivity_exclude)

    def sample_clock_sensitivity(self, *, reference, cell_type_map, exclude=(),
                                 condition=None, sample_column=None, cell_type_column=None,
                                 source=None, reference_source=None, reference_age_column=None,
                                 reference_donor_column=None, reference_batch_column=None,
                                 reference_cell_type_column=None, age_unit='days',
                                 min_cells=20, min_reference_cells=None, min_coverage=0.5,
                                 n_bootstrap=200, random_seed=0,
                                 key_added='maturity_sensitivity', baseline=None):
        """Whole-sample maturity clock refitted without one or more cell types of this object.

        Method form of ``sctidy.stats.maturity.sample_clock_sensitivity`` applied to this object;
        the object is not modified (the fit runs on a copy of the kept cells and the result's
        ``'query'`` is a new object). The query is restricted to the cells whose type is a key of
        ``cell_type_map`` minus ``exclude`` and the whole-sample clock is refitted, so the change
        in sample age shows how much each cell type drives the all-cell clock.

        Parameters
        ----------
        reference : required
            Reference ``AnnData`` or ``sctidy_object`` with counts and donor ages, or a reference
            bundle returned by ``read_reference``, as in ``estimate_maturity``.
        cell_type_map : required
            ``{query cell type: reference cell type}``; non-empty, string keys and values. Only
            query cells whose type is a key are kept; the mapping values do not affect the
            whole-sample fit.
        exclude : default ()
            Cell type names (keys of ``cell_type_map``) to drop, e.g. the dominant type; ``None``
            drops nothing, a string is rejected, unknown names raise ``ValueError``.
        condition : default None
            Sample-level experimental condition labels, as in ``estimate_maturity`` (``None`` uses
            the sample ids, a mapping or ``Series`` maps samples, or an obs column name).
        sample_column : default None
            Query obs column of samples; ``None`` treats all cells as one sample.
        cell_type_column : default None
            Query obs column of cell types; required.
        source : default None
            Query counts (``'X'``, ``'raw'``, ``'layer:<key>'``); ``None`` takes the registered
            counts source.
        reference_source : default None
            Reference counts, as ``source``.
        reference_age_column : default None
            Reference obs column of donor ages; required with ``reference``.
        reference_donor_column : default None
            Reference obs column of donors; required with ``reference``.
        reference_batch_column : default None
            Reference obs column of datasets.
        reference_cell_type_column : default None
            Reference obs column of cell types.
        age_unit : default 'days'
            Unit of the ages (``'days'`` or ``'weeks'`` for week+day strings).
        min_cells : default 20
            Minimum cells per query unit.
        min_reference_cells : default None
            Minimum cells per reference unit; ``None`` uses ``min_cells``.
        min_coverage : default 0.5
            Minimum fraction of each signature stage's genes present.
        n_bootstrap : default 200
            Random gene sets per signature set for the index z-scores.
        random_seed : default 0
            Seed for the random gene sets.
        key_added : default 'maturity_sensitivity'
            Prefix of the obs columns of the result's ``query`` object and key in its
            ``uns['sctidy']``.
        baseline : default None
            Result dict of an earlier ``estimate_maturity`` call (``level='sample'`` or ``'both'``;
            ``sample_level['estimates']`` is used when present) with one row per sample; not
            modified.

        Returns
        -------
        dict of the ``estimate_maturity(..., level='sample')`` fit on the kept cells
        (``estimates``, ``signatures``, ``calibration``, ``validation``, ``consistency``,
        ``query``, ``summary``) plus ``warnings`` (strings ``'<Category>: <message>'``) and
        ``comparison`` (``None`` without ``baseline``; otherwise ``sample``, ``condition``,
        ``n_cells_all_types``, ``age_all_types``, ``age_low_all_types``, ``age_high_all_types``,
        ``extrapolated_all_types``, ``n_cells_sensitivity``, ``age_sensitivity``,
        ``age_low_sensitivity``, ``age_high_sensitivity``, ``extrapolated_sensitivity``,
        ``delta_age`` (sensitivity minus all types, rounded to 2 decimals), ``rank_all_types`` and
        ``rank_sensitivity`` (descending age ranks among the shared samples)).

        Examples
        --------
        >>> sens = organoids.sample_clock_sensitivity(reference=fetal_ref, cell_type_map=cell_type_map, exclude=('DistalTubule',), sample_column='sample', cell_type_column='celltype', reference_age_column='pf_day', reference_donor_column='donor', reference_batch_column='dataset', reference_cell_type_column='cell_type', baseline=base)
        """
        from sctidy.stats.maturity import sample_clock_sensitivity
        return sample_clock_sensitivity(
            self, reference=reference, cell_type_map=cell_type_map, exclude=exclude,
            condition=condition, sample_column=sample_column, cell_type_column=cell_type_column,
            source=source, reference_source=reference_source,
            reference_age_column=reference_age_column, reference_donor_column=reference_donor_column,
            reference_batch_column=reference_batch_column,
            reference_cell_type_column=reference_cell_type_column, age_unit=age_unit,
            min_cells=min_cells, min_reference_cells=min_reference_cells,
            min_coverage=min_coverage, n_bootstrap=n_bootstrap,
            random_seed=random_seed, key_added=key_added, baseline=baseline)

    def estimate_reference_similarity(self, reference, *, sample_column=None, cell_type_column=None,
                                      source=None, reference_source=None,
                                      reference_cell_type_column='cell_type',
                                      reference_dataset_column='dataset',
                                      reference_n_cells_column='n_cells',
                                      min_reference_cells=20, min_query_cells=20,
                                      n_top_genes=2000, exclude_technical_genes=True,
                                      query_order=None, n_top_matches=5,
                                      support=None, sensitivity_sizes=None):
        """Similarity of this object's cell types to reference cell type consensus profiles.

        Method form of ``sctidy.annotation.reference_similarity.estimate_reference_similarity``
        applied to this object; this object is not modified. The returned dict has the same
        tables and keys as the module function.

        Parameters
        ----------
        reference : required
            Reference unit table (``AnnData`` or ``sctidy_object``), one pseudobulk unit per row
            (dataset or donor × cell type) with raw counts and a cell-count column, or a reference
            bundle returned by ``read_reference`` (a mapping holding ``'reference'``, ``'support'``
            and ``'lodo'``); a standard reference registers ``X`` as counts, so
            ``reference_source=None`` resolves to ``X``; never modified.
        sample_column : default None
            Metadata column of ``data`` holding the sample of each cell (query units with fewer
            than ``min_query_cells`` cells are dropped); ``None`` treats all cells as one sample
            ``'all'``.
        cell_type_column : default None
            Metadata column of ``data`` holding the query cell type; ``None`` uses the active
            identity.
        source : default None
            Name of the scTidy source for the query counts (``'X'``, ``'raw'`` or
            ``'layer:<name>'``); ``None`` needs a registered default counts source, otherwise
            ``ValueError``.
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
            Integer ≥ 1; reference units with fewer cells are dropped before the consensus profiles
            are built.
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
            Row order of the pooled similarity and ``top_matches`` tables; a subset of the query
            cell types is allowed, a single string, an empty value, unknown or duplicate names
            raise ``ValueError``. ``None`` keeps the table order.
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
        ``dict`` with these keys in this order: ``similarity`` (``pandas.DataFrame``, query cell
        type × reference cell type, unrounded), ``sample_similarity`` (``pandas.DataFrame``, index
        ``sample|cell_type``), ``top_matches`` (``query_cell_type``, ``n_cells``, ``top1_type``,
        ``top1_score``, …, ``top{n}`` columns, ``margin_top1_top2``, ``top1_n_datasets``; scores
        rounded to 3 decimals), ``sample_consistency`` (``sample``, ``query_cell_type``,
        ``n_cells``, ``top1_type``, ``top1_score``, ``top2_type``, ``top2_score``,
        ``matches_pooled_top1``, ``pooled_top1_type``, ``pooled_top1_rank_in_sample``,
        ``pooled_top1_score_in_sample``), ``cons_summary`` (``sample_consistency`` per query cell
        type, rows as ``similarity``: ``n_samples``, ``n_top1_agree``, ``worst_pooled_top1_rank``,
        ``min_pooled_top1_score``; ``NaN`` for a type without sample units, all ``NaN`` when there
        are none), ``reference_support`` (index ``reference_cell_type``; ``n_units``,
        ``n_datasets``, ``n_cells``; rows in the order of ``support`` when given, other types
        last), ``genes`` (``list[str]``), ``query_profile`` (log1p CPM of the pooled query cell
        types), ``reference_profile`` (reference consensus profiles), ``sample_profile`` (log1p CPM
        per query sample and cell type, index as ``sample_similarity``, columns named ``gene``) and
        ``parameters``; when ``support`` is given, ``annotation`` (the ``annotate_by_similarity``
        table) follows, and when ``sensitivity_sizes`` is given, ``sensitivity`` (the
        ``similarity_gene_set_sensitivity`` long table) follows in that order. Called from outside
        an object it returns a ``sctidy_dict`` (``dict`` subclass). One variable, nothing written
        to disk.

        Examples
        --------
        >>> similarity = query.estimate_reference_similarity(reference, sample_column='sample_id', source='layer:counts')
        """
        from sctidy.annotation.reference_similarity import estimate_reference_similarity
        return estimate_reference_similarity(
            self, reference, sample_column=sample_column, cell_type_column=cell_type_column,
            source=source, reference_source=reference_source,
            reference_cell_type_column=reference_cell_type_column,
            reference_dataset_column=reference_dataset_column,
            reference_n_cells_column=reference_n_cells_column,
            min_reference_cells=min_reference_cells, min_query_cells=min_query_cells,
            n_top_genes=n_top_genes, exclude_technical_genes=exclude_technical_genes,
            query_order=query_order, n_top_matches=n_top_matches,
            support=support, sensitivity_sizes=sensitivity_sizes)

    def build_maturity_reference(self, *, donor_column, age_column=None, donor_ages=None,
                                 cell_type_column=None, dataset_column=None, cell_type_map=None,
                                 min_cells=20, min_donors=3, species=None, level='cell_type',
                                 age_unit='days', source=None):
        """Build a pseudobulk maturity reference from this single-cell reference with donor ages.

        Method form of ``sctidy.stats.maturity_reference.build_maturity_reference`` applied to
        this object. This object is not modified; a new ``sctidy_object`` holds per-(dataset,
        donor, cell type) pseudobulk counts with donor ages, accepted directly by
        ``estimate_maturity(reference=...)``.

        Parameters
        ----------
        donor_column : required
            ``obs`` column of donors (non-empty strings; missing values raise ``ValueError``); or a
            ``{dataset: column}`` mapping when there are several datasets.
        age_column : default None
            ``obs`` column of donor ages (numbers, or week+day strings such as ``'12+3'``); give
            exactly one of ``age_column`` and ``donor_ages``. Every cell of a donor must carry the
            same finite age.
        donor_ages : default None
            Ages instead of an obs column: a pandas DataFrame with columns ``donor`` and ``age``
            (optional ``dataset``) or a mapping ``{donor: age}``. Without a ``dataset`` column the
            donor key applies to every dataset that has that donor. Extra rows are ignored; every
            (dataset, donor) in the reference needs an age.
        cell_type_column : default None
            ``obs`` column of cell types; required at ``level='cell_type'``. Cells with a missing
            type are dropped. A ``{dataset: column}`` mapping is accepted with several datasets.
        dataset_column : default None
            For a single object, ``obs`` column whose values name datasets (``None`` gives the
            single dataset ``'reference'``). Must be ``None`` for a mapping input.
        cell_type_map : default None
            ``{raw: mapped}`` applied to all datasets, or ``{dataset: {raw: mapped}}``; do not mix
            the two forms. Labels absent from the map are unchanged; raw labels mapped to the same
            name are merged (counts and cells summed). Ignored at ``level='sample'``.
        min_cells : default 20
            Positive non-bool integer; units with fewer cells are dropped.
        min_donors : default 3
            Non-bool integer >= 3; donors (distinct dataset x donor) required for each cell type
            (also at least 3 distinct ages).
        species : default None
            ``'human'``, ``'mouse'`` or ``None``; when given, outdated gene symbols in the
            pseudobulk ``var_names`` are renamed with ``update_gene_symbols``.
        level : default 'cell_type'
            ``'cell_type'`` (donor x cell type units) or ``'sample'`` (one unit per donor with
            ``cell_type`` ``'all'``; ``cell_type_column`` and ``cell_type_map`` are ignored and all
            cells count).
        age_unit : default 'days'
            ``'days'`` or ``'weeks'``; unit of the recorded ages (week+day strings are converted to
            it).
        source : default None
            Count source passed to ``aggregate_pseudobulk``: ``'X'``, ``'raw'`` or
            ``'layer:<key>'``; ``None`` takes the counts source registered on each object.

        Returns
        -------
        ``sctidy_object`` wrapping the pseudobulk reference ``AnnData`` (as
        ``build_maturity_reference``).

        Examples
        --------
        >>> ref = obj.build_maturity_reference(donor_column='donor', age_column='pf_day', cell_type_column='cell_type', dataset_column='dataset')
        """
        from sctidy.stats.maturity_reference import build_maturity_reference
        return build_maturity_reference(
            self, donor_column=donor_column, age_column=age_column, donor_ages=donor_ages,
            cell_type_column=cell_type_column, dataset_column=dataset_column,
            cell_type_map=cell_type_map, min_cells=min_cells, min_donors=min_donors,
            species=species, level=level, age_unit=age_unit, source=source)

    def build_state_reference(self, *, state_map, dataset_column='dataset', donor_column='donor',
                              label_column='author_label', compartment=None, age_column=None,
                              source=None, min_cells=20, validate=True, n_top_genes=2000,
                              exclude_technical_genes=True, min_datasets_validated=3,
                              min_units_validated=6, min_datasets_exploratory=2,
                              min_units_exploratory=2, lodo_high_donor=1.0,
                              lodo_high_dataset=1.0, lodo_medium_donor=0.75,
                              lodo_medium_dataset=0.5):
        """Build a pseudobulk level-3 state reference with support tiers and LODO validation.

        Method form of ``sctidy.annotation.state_reference.build_state_reference`` applied to
        this object; returns the same result dict (``reference``, ``support``, ``lodo``,
        ``excluded``, ``parameters``).

        Parameters
        ----------
        state_map : required
            Non-empty mapping ``{(dataset, author_label): state}``; labels mapped to the same state
            are merged.
        dataset_column : default 'dataset'
            Obs column of dataset labels; values must be non-empty.
        donor_column : default 'donor'
            Obs column of donor labels; values must be non-empty.
        label_column : default 'author_label'
            Obs column of author labels; missing labels are ignored.
        compartment : default None
            Optional compartment name recorded in the support table.
        age_column : default None
            Optional numeric obs column of donor age; one age per (dataset, donor), a missing age
            excludes that donor's units.
        source : default None
            Count source passed to ``aggregate_pseudobulk``; ``None`` uses the registered counts
            source.
        min_cells : default 20
            Minimum cells per (dataset, donor, state) unit.
        validate : default True
            Run donor-level and dataset-level leave-one-out validation.
        n_top_genes : default 2000
            Number of variable genes passed to ``estimate_reference_similarity`` in each LODO fold.
        exclude_technical_genes : default True
            Bool; drop technical genes from the similarity gene set in each LODO fold.
        min_datasets_validated : default 3
            Minimum datasets for the ``validated`` support tier.
        min_units_validated : default 6
            Minimum units for the ``validated`` support tier.
        min_datasets_exploratory : default 2
            Minimum datasets for the ``exploratory`` support tier.
        min_units_exploratory : default 2
            Minimum units for the ``exploratory`` support tier.
        lodo_high_donor : default 1.0
            Donor-level LODO accuracy at or above which confidence can be ``high``.
        lodo_high_dataset : default 1.0
            Dataset-level LODO accuracy at or above which confidence can be ``high``.
        lodo_medium_donor : default 0.75
            Donor-level LODO accuracy at or above which confidence can be ``medium``.
        lodo_medium_dataset : default 0.5
            Dataset-level LODO accuracy at or above which confidence can be ``medium``.

        Returns
        -------
        ``dict`` with keys ``reference``, ``support``, ``lodo``, ``excluded`` and ``parameters``
        (as ``build_state_reference``).

        Examples
        --------
        >>> out = obj.build_state_reference(state_map={('fetal1', 'podocyte_mature'): 'mature'}, age_column='age')
        """
        from sctidy.annotation.state_reference import build_state_reference
        return build_state_reference(
            self, state_map=state_map, dataset_column=dataset_column, donor_column=donor_column,
            label_column=label_column, compartment=compartment, age_column=age_column,
            source=source, min_cells=min_cells, validate=validate, n_top_genes=n_top_genes,
            exclude_technical_genes=exclude_technical_genes,
            min_datasets_validated=min_datasets_validated,
            min_units_validated=min_units_validated,
            min_datasets_exploratory=min_datasets_exploratory,
            min_units_exploratory=min_units_exploratory, lodo_high_donor=lodo_high_donor,
            lodo_high_dataset=lodo_high_dataset, lodo_medium_donor=lodo_medium_donor,
            lodo_medium_dataset=lodo_medium_dataset)

    def harmonize_author_labels(self, *, dataset_column='dataset', label_column='author_label',
                                parent_column=None, source=None, min_cells=20,
                                max_cells_per_label=500, random_seed=0, features=None,
                                min_auroc=0.8, min_purity=0.8, max_dense_bytes=4294967296):
        """Propose unified cross-dataset level-3 states for author labels.

        Method form of ``sctidy.annotation.label_harmonization.harmonize_author_labels`` applied
        to this object; returns the same result dict (``mapping``, ``clusters``, ``matches``,
        ``auroc``, ``state_map``, ``parameters``).

        Parameters
        ----------
        dataset_column : default 'dataset'
            Obs column of dataset labels (non-empty strings without ``'|'``; missing values raise).
        label_column : default 'author_label'
            Obs column of author labels; missing, blank or literal ``'nan'``/``'None'`` cells are
            ignored.
        parent_column : default None
            Optional obs column of parent (lineage) labels; labels are compared only within one
            dominant parent and labels with dominant parent fraction below ``min_purity`` are
            excluded.
        source : default None
            Expression source (``'X'``, ``'raw'`` or ``'layer:<key>'``); ``None`` resolves the
            registered raw-counts source.
        min_cells : default 20
            Non-bool integer >= 1; pairs with fewer cells get status ``'insufficient_cells'``.
        max_cells_per_label : default 500
            Non-bool integer >= 1; cells kept per pair before MetaNeighbor (subsampled with
            ``random_seed``).
        random_seed : default 0
            Non-bool integer >= 0; seed of the cell-subsampling generator.
        features : default None
            Passed unchanged to ``run_metaneighbor``: ``None``, a boolean ``var`` column name or a
            list of feature IDs.
        min_auroc : default 0.8
            Finite real in [0, 1]; pairwise score threshold for clustering.
        min_purity : default 0.8
            Finite real in (0, 1]; dominant-parent fraction threshold.
        max_dense_bytes : default 4294967296
            Positive non-bool integer; dense memory bound passed to ``run_metaneighbor``.

        Returns
        -------
        ``dict`` with keys ``mapping``, ``clusters``, ``matches``, ``auroc``, ``state_map`` and
        ``parameters`` (as ``harmonize_author_labels``).

        Examples
        --------
        >>> out = obj.harmonize_author_labels(dataset_column='dataset', label_column='author_label')
        """
        from sctidy.annotation.label_harmonization import harmonize_author_labels
        return harmonize_author_labels(
            self, dataset_column=dataset_column, label_column=label_column,
            parent_column=parent_column, source=source, min_cells=min_cells,
            max_cells_per_label=max_cells_per_label, random_seed=random_seed,
            features=features, min_auroc=min_auroc, min_purity=min_purity,
            max_dense_bytes=max_dense_bytes)

    @single_threaded
    def run_slingshot(self, *, groupby=None, reduction, start_cluster=None, end_clusters=None,
                      n_epochs=10, approx_points=None, key_added='slingshot', overwrite=False,
                      inplace=False) -> 'sctidy_object':
        """Connects cluster centres by a minimum spanning tree on covariance-scaled distances, defines
        lineages from the start cluster to the leaves, and fits weighted principal curves with
        shrinkage, giving per-lineage pseudotime and cell weights. Fitting has no random component
        and is deterministic (branch curves averaged in lineage order). The input is not modified
        unless ``inplace=True``.

        Method form of ``sctidy.trajectory.slingshot.run_slingshot`` applied to this object.

        Parameters
        ----------
        groupby : default None
            ``obs`` column of cluster labels: nonempty strings (categorical or object), no missing
            values, not numeric/boolean; at least two clusters. Every cluster needs more cells than
            embedding dimensions and a nonsingular covariance. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        reduction : required
            Reduction name (e.g. ``'umap'`` reads ``obsm['X_umap']``); dense, finite, real, at
            least two columns. Storage keys such as ``'X_umap'`` are rejected.
        start_cluster : default None
            Root cluster label. ``None`` uses the first cluster in category order, which must then
            not be an end cluster.
        end_clusters : default None
            Cluster label or list of unique labels forced to be leaves. Cannot include the start
            cluster.
        n_epochs : default 10
            Number of fitting epochs; integer >= 1.
        approx_points : default None
            Points each principal curve is resampled to. ``None`` uses 150 when there are more than
            150 cells and no resampling otherwise; ``0`` disables resampling; otherwise an integer
            >= 2.
        key_added : default 'slingshot'
            Lowercase snake_case storage key; must differ from ``groupby``.
        overwrite : default False
            Bool; replace existing outputs under ``key_added``.
        inplace : default False
            Bool; write into ``data`` and return it, otherwise return a new object.

        Returns
        -------
        AnnData (or ``sctidy_object``) with ``obsm[f'{key_added}_pseudotime']`` and
        ``obsm[f'{key_added}_weights']`` (cells x lineages),
        ``obs[f'{key_added}_unified_pseudotime']`` (recorded as the default pseudotime column,
        ``uns['sctidy']['defaults']['pseudotime']``), and ``uns[key_added]`` with
        ``lineage_names``, ``lineages``, ``curves``, ``curve_order``, ``mst_edges``,
        ``branch_clusters``, ``cluster_order``, parameters, ``storage`` and ``backend``.

        Examples
        --------
        >>> obj = obj.run_slingshot(groupby='celltype', reduction='umap', start_cluster='HSC')
        """
        from sctidy.trajectory.slingshot import run_slingshot
        result = run_slingshot(self, groupby=groupby, reduction=reduction,
                               start_cluster=start_cluster, end_clusters=end_clusters,
                               n_epochs=n_epochs, approx_points=approx_points,
                               key_added=key_added, overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def set_metadata(self, table, *, columns=None, id_column='obs_id', overwrite=False,
                     allow_partial=False, inplace=False) -> 'sctidy_object':
        """Joins a table into ``obs`` by ID after validating every column, then commits one new obs
        frame atomically. Categorical target columns keep their levels and ordering.

        Method form of ``sctidy.core.single_cell.set_metadata`` applied to this object.

        Parameters
        ----------
        table : required
            ``pandas.DataFrame`` containing ``id_column`` with unique IDs that all exist in
            obs_names.
        columns : default None
            Table columns to write; ``None`` writes all except ``id_column``.
        id_column : default 'obs_id'
            Nonempty name of the ID column in ``table``; must not be an obs column.
        overwrite : default False
            Allow replacing existing obs columns.
        allow_partial : default False
            Allow a table covering only some cells; uncovered cells keep old values or get missing
            values.
        inplace : default False
            Modify ``adata`` instead of returning a copy.

        Returns
        -------
        Object of the input type (``AnnData`` or ``sctidy_object``) with updated ``obs`` (a copy
        unless ``inplace=True``).

        Examples
        --------
        >>> obj = obj.set_metadata(annotation_table, columns=['cell_label'], id_column='obs_id')
        """
        from sctidy.core.single_cell import set_metadata
        result = set_metadata(self, table, columns=columns, id_column=id_column,
                              overwrite=overwrite, allow_partial=allow_partial, inplace=inplace)
        return result

    @single_threaded
    def map_annotations(self, *, groupby=None, mapping, column, overwrite=False, unmapped='error',
                        inplace=False) -> 'sctidy_object':
        """Maps group labels (e.g. cluster IDs) to annotations through a dict and writes them to a new
        obs column via ``set_metadata``.

        Method form of ``sctidy.core.single_cell.map_annotations`` applied to this object.

        Parameters
        ----------
        groupby : default None
            Existing obs column whose values are looked up. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        mapping : required
            Mapping from group value to annotation; missing-value (NA) keys are not allowed (groups
            absent from the mapping follow ``unmapped``).
        column : required
            Nonempty output obs column name other than ``obs_id``.
        overwrite : default False
            Allow replacing an existing column.
        unmapped : default 'error'
            Policy for unmapped or missing groups: ``'error'``, ``'na'`` (missing value) or
            ``'keep'`` (keep the original value; missing stays missing).
        inplace : default False
            Modify ``adata`` instead of returning a copy.

        Returns
        -------
        Object of the input type (``AnnData`` or ``sctidy_object``) with the annotation column (a
        copy unless ``inplace=True``).

        Examples
        --------
        >>> obj = obj.map_annotations(groupby='seurat_louvain_res_0_5', mapping={'0': 'T cell', '1': 'B cell', '2': 'Monocyte'}, column='celltype_manual', unmapped='na')
        """
        from sctidy.core.single_cell import map_annotations
        result = map_annotations(self, groupby=groupby, mapping=mapping, column=column,
                                 overwrite=overwrite, unmapped=unmapped, inplace=inplace)
        return result

    @single_threaded
    def build_spatial_neighbors(self, *, coordinate_key='spatial', library_column=None, key_added, units,
                                k=None, radius=None, overwrite=False,
                                inplace=False) -> 'sctidy_object':
        """Builds a binary, symmetric, off-diagonal CSR connectivity graph and a matching Euclidean
        distance graph independently within each library (no cross-library edges), using either k
        nearest neighbours or a fixed radius; the kNN union is symmetrised. Accepts AnnData or
        ``sctidy_object``; by default returns a detached object of the input type and does not
        modify the input.

        Method form of ``sctidy.spatial.analysis.build_spatial_neighbors`` applied to this object.

        Parameters
        ----------
        coordinate_key : default 'spatial'
            ``obsm`` key holding finite real coordinates with at least two columns. Default
            ``'spatial'``, where the scTidy spatial readers (and scanpy) store coordinates.
        library_column : default None
            ``obs`` column identifying libraries/sections; must exist and have no missing values.
            Graphs are built separately per library. ``None`` takes the library column recorded on
            the object (``uns['sctidy']['spatial']['library_column']``: ``'library_id'``, written
            by ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and kept by subsetting,
            saving and ``run_samples_integration`` when every sample records it) and raises when
            none is recorded (single-cell objects record none).
        key_added : required
            Nonblank string; writes ``obsp['<key_added>_connectivities']``,
            ``obsp['<key_added>_distances']`` and metadata in ``uns[key_added]``.
        units : required
            Nonblank string describing the coordinate units; recorded in metadata, no conversion is
            done.
        k : default None
            Positive integer number of nearest neighbours (capped at library size minus one).
            Exactly one of ``k`` or ``radius`` is required.
        radius : default None
            Positive real radius in coordinate units; the boundary is included. Exactly one of
            ``k`` or ``radius`` is required.
        overwrite : default False
            Bool; must be ``True`` to replace an existing ``uns[key_added]`` or either ``obsp``
            graph.
        inplace : default False
            Bool; ``True`` writes into the input (views rejected) and returns it.

        Returns
        -------
        AnnData or ``sctidy_object`` (same type as input) with the two ``obsp`` graphs and
        ``uns[key_added]`` metadata (``connectivities_key``, ``distances_key``, ``coordinate_key``,
        ``library_column``, ``units``, ``method`` ``'knn'``/``'radius'``, ``parameter``,
        ``tie_policy``, ``coordinate_conversion``).

        Examples
        --------
        >>> obj = obj.build_spatial_neighbors(coordinate_key='spatial', key_added='spatial_knn', units='pixel', k=6)
        """
        from sctidy.spatial.analysis import build_spatial_neighbors
        result = build_spatial_neighbors(self, coordinate_key=coordinate_key,
                                         library_column=library_column, key_added=key_added,
                                         units=units, k=k, radius=radius, overwrite=overwrite,
                                         inplace=inplace)
        return result

    @single_threaded
    def build_banksy_matrix(self, *, source=None, coordinate_key='spatial', lambda_value, n_neighbors=15,
                            nbr_weight_decay='scaled_gaussian', max_m=1) -> 'sctidy_object':
        """Runs upstream ``initialize_banksy`` and ``generate_banksy_matrix`` on the selected
        expression and 2D coordinates, producing own-expression, neighbour-mean and azimuthal Gabor
        filter (AGF) blocks with per-feature z-scoring and lambda mixing. Upstream expects
        normalized expression of pre-selected (e.g. highly variable) features; nothing is
        transformed or selected here, and the selected matrix is densified. The input is never
        modified.

        Method form of ``sctidy.spatial.banksy.build_banksy_matrix`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; values must be finite real
            numeric. ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        coordinate_key : default 'spatial'
            ``obsm`` key of finite (x, y) coordinates with exactly two columns. All cells form one
            coordinate frame (no per-library graphs); offset or split multi-sample data first.
            Default ``'spatial'``, where the scTidy spatial readers (and scanpy) store coordinates.
        lambda_value : required
            Neighbourhood contribution in [0, 1] (upstream ``lambda_param``); the own-expression
            block is scaled by sqrt(1 - lambda).
        n_neighbors : default 15
            Integer >= 1, spatial neighbours of the m = 0 graph; the order-m AGF graph uses
            ``n_neighbors * (m + 1)``. Requires ``n_obs > n_neighbors * (max_m + 1)``.
        nbr_weight_decay : default 'scaled_gaussian'
            Neighbour weight decay: ``'scaled_gaussian'``, ``'reciprocal'``,
            ``'reciprocal_squared'``, ``'uniform'`` or ``'ranked'`` (``'ranked'`` only with
            ``max_m=0``). Rows are normalized to sum 1.
        max_m : default 1
            Integer >= 0, maximum AGF order; ``0`` gives only own and neighbour-mean blocks, ``1``
            adds the first-order AGF block.

        Returns
        -------
        new AnnData or ``sctidy_object`` (same type as input) with dense float64 ``X`` of shape
        cells x ((max_m + 2) * n_features), ``var_names`` ``<feature>`` and ``<feature>_nbr_<m>``,
        ``var`` columns ``feature``, ``is_nbr``, ``k``, a copy of ``obs``, the coordinates in
        ``obsm[coordinate_key]`` and parameters in ``uns['banksy']``.

        Examples
        --------
        >>> obj = obj.build_banksy_matrix(source='layer:lognorm', coordinate_key='spatial', lambda_value=0.2, n_neighbors=15)
        """
        from sctidy.spatial.banksy import build_banksy_matrix
        result = build_banksy_matrix(self, source=source, coordinate_key=coordinate_key,
                                     lambda_value=lambda_value, n_neighbors=n_neighbors,
                                     nbr_weight_decay=nbr_weight_decay, max_m=max_m)
        return result

    @single_threaded
    def build_niche_assay(self, *, coordinate_key='spatial', groupby=None, library_column=None, n_neighbors=20,
                          n_niches=4, n_start=30, max_iter=10, random_seed=1, key_added='niches',
                          overwrite=False, inplace=False) -> 'sctidy_object':
        """For each cell, counts the labels of its ``n_neighbors`` nearest cells in physical space
        (exact Euclidean kNN, the cell itself included), scales each label column as Seurat sparse
        ``ScaleData`` (clipped at 10), and clusters cells with R-compatible ``kmeans``
        (Hartigan-Wong) after ``set.seed(random_seed)``. By default returns a detached object of
        the input type; the input is not modified.

        Method form of ``sctidy.spatial.niche.build_niche_assay`` applied to this object.

        Parameters
        ----------
        coordinate_key : default 'spatial'
            ``obsm`` key of finite real (x, y) coordinates with exactly two columns. Default
            ``'spatial'``, where the scTidy spatial readers (and scanpy) store coordinates.
        groupby : default None
            ``obs`` column of cell labels without missing values; label order is category order of
            present categories, or sorted strings. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        library_column : default None
            Optional ``obs`` column (no missing values) of tissue sections; neighbours are searched
            within each library only, while scaling and k-means run once over all cells so niche
            labels are shared.
        n_neighbors : default 20
            Positive integer number of neighbours including the cell itself; reduced to ``n - 1``
            with a warning when a library has fewer cells.
        n_niches : default 4
            Integer >= 2, number of k-means clusters.
        n_start : default 30
            Positive integer number of k-means random starts.
        max_iter : default 10
            Positive integer maximum k-means iterations.
        random_seed : default 1
            Integer used with R ``set.seed`` semantics for the k-means starts.
        key_added : default 'niches'
            Nonblank string; writes ``obs[key_added]``, ``obsm['<key_added>_counts']``,
            ``obsm['<key_added>_scaled']`` and ``uns[key_added]``.
        overwrite : default False
            Bool; must be ``True`` to replace existing destinations.
        inplace : default False
            Bool; ``True`` writes into and returns the input (views rejected).

        Returns
        -------
        AnnData or ``sctidy_object`` (same type as input) with categorical ``obs[key_added]``
        (``'1'``..``str(n_niches)``), int64 neighbourhood counts and float64 scaled counts in
        ``obsm``, and ``uns[key_added]`` holding labels, k-means centers, ``withinss``, ``size``,
        ``tot_withinss``, ``totss``, ``betweenss``, ``iter``, ``ifault`` and the parameters.

        Examples
        --------
        >>> obj = obj.build_niche_assay(coordinate_key='spatial', groupby='celltype', library_column='library_id', n_niches=4)
        """
        from sctidy.spatial.niche import build_niche_assay
        result = build_niche_assay(self, coordinate_key=coordinate_key, groupby=groupby,
                                   library_column=library_column, n_neighbors=n_neighbors,
                                   n_niches=n_niches, n_start=n_start, max_iter=max_iter,
                                   random_seed=random_seed, key_added=key_added,
                                   overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def add_ucell_score(self, *, signatures, source='X', max_rank=1500, ties_method='average',
                        missing_genes='impute', chunk_size=500, w_neg=1.0, suffix='_UCell',
                        n_jobs=1, overwrite=True, inplace=False, store_ranks=False,
                        ranks=None) -> 'sctidy_object':
        """Adds one ``obs`` score column ``<module><suffix>`` per signature from an explicitly
        selected source of finite non-negative expression. Optionally stores or reuses a genes x
        cells rank record in ``uns['ucell_ranks']``. Returns a copy unless ``inplace=True``.

        Method form of ``sctidy.pp.ucell_scoring.add_ucell_score`` applied to this object.

        Parameters
        ----------
        signatures : required
            Non-empty mapping module name -> gene sequence; trailing ``+``/``-`` marks
            positive/negative genes. Duplicates, sign conflicts and surrounding whitespace are
            rejected.
        source : default 'X'
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` (R ``layer='counts'`` corresponds to
            ``'layer:counts'``).
        max_rank : default 1500
            Maximum rank passed to pyUCell; must give a valid U-statistic denominator for each
            signature size.
        ties_method : default 'average'
            Rank tie handling: ``'average'``, ``'min'``, ``'max'``, ``'dense'`` or ``'ordinal'``.
        missing_genes : default 'impute'
            Backend policy for signature genes absent from the source: ``'impute'`` or ``'skip'``;
            partially missing signatures warn, fully missing ones are rejected.
        chunk_size : default 500
            Cells per backend chunk (R default is 100).
        w_neg : default 1.0
            Finite non-negative weight of the negative gene set (R ``negative_weight``).
        suffix : default '_UCell'
            String appended to module names for output columns.
        n_jobs : default 1
            Only ``1`` is supported in this release (R ``core_count``).
        overwrite : default True
            Python bool; ``False`` rejects existing score columns or rank storage before
            computation.
        inplace : default False
            Python bool; modify and return the input.
        store_ranks : default False
            Python bool; store the rank record (``matrix``, ``feature_ids``, ``obs_ids``,
            ``max_rank``, ``ties_method``, ``source``, ``schema_version``) in
            ``uns['ucell_ranks']``.
        ranks : default None
            Previously stored rank record to reuse; IDs, order and ranking parameters must match
            exactly. It does not authenticate expression values.

        Returns
        -------
        Object of the input type with the score columns in ``obs``.

        Examples
        --------
        >>> obj = obj.add_ucell_score(signatures={'Tcell': ['CD3E', 'CD3D', 'CD2'], 'Bcell': ['MS4A1', 'CD79A', 'CD19']}, source='layer:counts')
        """
        from sctidy.pp.ucell_scoring import add_ucell_score
        result = add_ucell_score(self, signatures=signatures, source=source, max_rank=max_rank,
                                 ties_method=ties_method, missing_genes=missing_genes,
                                 chunk_size=chunk_size, w_neg=w_neg, suffix=suffix,
                                 n_jobs=n_jobs, overwrite=overwrite, inplace=inplace,
                                 store_ranks=store_ranks, ranks=ranks)
        return result

    @single_threaded
    def run_diffusion_map(self, *, source=None, mask_var=None, n_comps=20, metric='cosine',
                          distance_matrix=None, weight_by_var=True, key_added='diffmap',
                          random_seed=101, overwrite=False, inplace=False) -> 'sctidy_object':
        """Native port of Seurat 6.0.1 ``RunDiffusionMap`` (destiny 3.28.0 ``DiffusionMap``,
        local-sigma Gaussian kernel with density normalisation); not Scanpy ``tl.diffmap``.
        Duplicate cells are rejected and eigenvector signs are normalised.

        Method form of ``sctidy.pp.dimensionality.run_diffusion_map`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'`` (raw must share the main var
            axis). Seurat uses scale.data; sparse input is densified. ``None`` uses
            ``'layer:scaled'`` (the ``scale_data`` output) and raises when that layer is absent;
            counts or log1p values are never substituted.
        mask_var : default None
            Bool var column selecting features (e.g. ``'highly_variable'``); ``None`` uses all.
            Constant selected features are dropped with a warning. Not allowed with
            ``distance_matrix``.
        n_comps : default 20
            Positive integer, capped at ``n_obs``; destiny requires ``n_obs > n_comps + 1``.
        metric : default 'cosine'
            ``'cosine'`` (1 - Pearson correlation), ``'euclidean'`` or ``'rankcor'``.
        distance_matrix : default None
            Optional precomputed n_obs x n_obs ndarray or DataFrame (labels equal to obs_names):
            exactly symmetric, zero diagonal, positive off-diagonal.
        weight_by_var : default True
            Bool; if True the embedding is ``eigenvectors * sqrt(max(eigenvalue, 0))``.
        key_added : default 'diffmap'
            Writes ``obsm['X_<key_added>']`` and ``uns[key_added]``.
        random_seed : default 101
            Seurat ``seed.use``; affects only the ARPACK start vector for more than 3000 cells.
        overwrite : default False
            Allow replacing existing outputs.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        Object of the input type with ``obsm['X_<key_added>']`` (cells x n_comps) and
        ``uns[key_added]`` holding ``stdev`` (raw eigenvalues), ``sigma``, ``features`` and
        ``params``.

        Examples
        --------
        >>> obj = obj.run_diffusion_map(source='layer:scaled', mask_var='highly_variable', n_comps=20)
        """
        from sctidy.pp.dimensionality import run_diffusion_map
        result = run_diffusion_map(self, source=source, mask_var=mask_var, n_comps=n_comps,
                                   metric=metric, distance_matrix=distance_matrix,
                                   weight_by_var=weight_by_var, key_added=key_added,
                                   random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return result

    @single_threaded
    def normalize_log1p(self, *, source=None, target_sum=10000.0, layer='lognorm', set_x=False, route=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Library-size normalisation followed by natural ``log1p``, written as a float CSR layer;
        counts are never replaced. Zero-library cells stay zero with a warning.

        Method form of ``sctidy.pp.scanpy_workflow.normalize_log1p`` applied to this object.

        Parameters
        ----------
        source : default None
            Counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) with nonnegative integers; its
            feature axis must exactly match the main ``var``. ``None`` picks the source registered
            as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the
            only counts source (the object default from ``set_default_source`` chooses among
            several); it raises when there is none.
        target_sum : default 10000.0
            Finite positive total per cell after scaling. Must be a whole number for
            ``route='seurat'``.
        layer : default 'lognorm'
            Nonblank name of the output layer; cannot be the source layer.
        set_x : default False
            Bool. ``True`` also replaces ``X`` with the normalised values and sets
            ``uns['log1p']``; not allowed with ``source='X'``.
        route : default None
            ``'seurat'`` (Seurat route: reproduces Seurat 6.0.1
            ``NormalizeData(normalization.method='LogNormalize')``) or ``'scanpy'`` (scanpy route:
            ``scanpy.pp.normalize_total`` + ``scanpy.pp.log1p``). The two differ only in
            floating-point rounding. ``None`` follows the object's workflow (``set_workflow``):
            ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        overwrite : default False
            Bool. Required if the target layer already exists.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with the normalised layer (and ``X`` when ``set_x=True``).

        Examples
        --------
        >>> obj = obj.normalize_log1p(source='layer:counts', target_sum=1e4, layer='lognorm')
        """
        from sctidy.pp.scanpy_workflow import normalize_log1p
        result = normalize_log1p(self, source=source, target_sum=target_sum, layer=layer, set_x=set_x, route=route, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def mark_low_expression(self, *, source=None, min_cells=3, min_counts=0, key_added='low_expression', overwrite=False, inplace=False) -> 'sctidy_object':
        """Adds a boolean ``var`` column marking features detected (``count > min_counts``) in fewer
        than ``min_cells`` cells. Features are not removed and the matrix is unchanged.

        Method form of ``sctidy.pp.scanpy_workflow.mark_low_expression`` applied to this object.

        Parameters
        ----------
        source : default None
            Counts source with the same feature axis as main ``var``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        min_cells : default 3
            Integer >= 1: features detected in fewer cells are marked ``True``.
        min_counts : default 0
            Integer >= 0: a cell counts as detecting a feature when its count is strictly greater
            than this value.
        key_added : default 'low_expression'
            Nonblank name of the output ``var`` column.
        overwrite : default False
            Bool. Required if ``key_added`` already exists.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with the boolean ``var[key_added]`` column.

        Examples
        --------
        >>> obj = obj.mark_low_expression(source='layer:counts', min_cells=3)
        """
        from sctidy.pp.scanpy_workflow import mark_low_expression
        result = mark_low_expression(self, source=source, min_cells=min_cells, min_counts=min_counts, key_added=key_added, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def select_highly_variable(self, *, source=None, route=None, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine=None, exclude_genes=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Marks (never subsets) highly variable genes with ``scanpy.pp.highly_variable_genes``,
        writing the Scanpy HVG columns (``highly_variable``, ``means``, ...) to ``var`` and
        settings to ``uns['hvg']``. Existing HVG columns are reserved and cleared only with
        ``overwrite=True``; downstream graphs and representations are not recomputed.

        Method form of ``sctidy.pp.scanpy_workflow.select_highly_variable`` applied to this object.

        Parameters
        ----------
        source : default None
            Source with the same feature axis as main ``var``: integer counts for ``'seurat'``
            (vst), natural-log1p normalised values for ``'scanpy'``. ``None`` picks from
            ``uns['sctidy']['sources']``: the raw-counts source (``'layer:counts'`` first) for
            ``'seurat'``, the one natural-log1p source (``'layer:lognorm'`` after
            ``normalize_log1p``) for ``'scanpy'``; it raises when none matches.
        route : default None
            ``'seurat'`` (Seurat route: Seurat ``vst`` on counts, run as Scanpy
            ``flavor='seurat_v3'``; requires ``scikit-misc``) or ``'scanpy'`` (scanpy route:
            Scanpy's default dispersion rule, Scanpy ``flavor='seurat'``; the caller declares the
            source is natural-log1p normalised). No automatic fallback. ``None`` follows the
            object's workflow (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else
            ``'seurat'``.
        n_top_genes : required
            Integer in [1, n_vars]: number of genes to mark (ties may change the exact number).
        batch_column : default None
            Optional obs column of string batch labels for batch-aware selection.
        n_bins : default 20
            Integer >= 2, forwarded to Scanpy (number of mean-expression bins).
        span : default 0.3
            Real in (0, 1], forwarded to Scanpy (loess span for ``route='seurat'``).
        batch_combine : default None
            How per-batch selections are merged when ``batch_column`` is given: ``'seurat'``
            (Seurat route: Seurat 5+/6 ``FindVariableFeatures`` on split layers with
            ``.GetConsensusFeatures``; requires ``route='seurat'``) or ``'scanpy'`` (Scanpy's
            rule); ``None`` uses the value of ``route``. Ignored without ``batch_column``.
        exclude_genes : default None
            Optional gene ID or list of gene IDs (``var_names``) masked before the computation,
            e.g. chrY genes and ``XIST``/``TSIX`` in a mixed-sex integration. The ``n_top_genes``
            are chosen among the remaining genes (bins, ranks and batch counts are computed without
            the masked genes); masked genes are not variable and have NaN statistics. Absent IDs
            are ignored with a warning; ``n_top_genes`` must not exceed the remaining genes.
        overwrite : default False
            Bool. Required when HVG columns or ``uns['hvg']`` already exist.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with HVG columns in ``var``.

        Examples
        --------
        >>> obj = obj.select_highly_variable(source='layer:counts', n_top_genes=2000)
        """
        from sctidy.pp.scanpy_workflow import select_highly_variable
        result = select_highly_variable(self, source=source, route=route, n_top_genes=n_top_genes, batch_column=batch_column, n_bins=n_bins, span=span, batch_combine=batch_combine, exclude_genes=exclude_genes, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def scale_data(self, *, source=None, layer='scaled', zero_center=True, max_value=None, mask_var=None, allow_dense=False, max_dense_bytes=20_000_000_000, route=None, vars_to_regress=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Per-feature scaling into a separate layer; the source is unchanged. Without ``mask_var``
        the layer is dense float64 over all features; with ``mask_var`` only the selected features
        are scaled and stored in a CSR layer (zeros for unselected features). Non-finite scaled
        values raise an error.

        Method form of ``sctidy.pp.scanpy_workflow.scale_data`` applied to this object.

        Parameters
        ----------
        source : default None
            Finite numeric source (``'X'``, ``'raw'`` or ``'layer:<key>'``) with the same feature
            axis as main ``var``. ``None`` picks the one source registered as natural-log1p
            normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none.
        layer : default 'scaled'
            Nonblank output layer name; cannot be the source layer.
        zero_center : default True
            Bool. Centre each feature to mean zero.
        max_value : default None
            Positive clipping value, or ``None`` for no clipping. ``'scanpy'`` clips both tails
            (only the upper tail when ``zero_center=False``); ``'seurat'`` clips only the upper
            tail (Seurat's default is 10).
        mask_var : default None
            Name of a nonmissing boolean ``var`` column selecting the features to scale; ``None``
            scales all features.
        allow_dense : default False
            Bool. Must be ``True`` to densify a sparse source.
        max_dense_bytes : default 20000000000
            Positive limit in bytes on the dense work array plus the output layer; exceeding it
            raises an error.
        route : default None
            ``'seurat'`` (Seurat route: mirrors Seurat ``ScaleData``: optional regression,
            centring, sd with n-1, constant features set to 0, upper-tail clipping; pass
            ``max_value=10`` for the ScaleData clip) or ``'scanpy'`` (scanpy route:
            ``scanpy.pp.scale``). ``None`` follows the object's workflow (``set_workflow``):
            ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        vars_to_regress : default None
            Obs column name or list of unique names regressed out by OLS with intercept before
            scaling (numeric columns as is, string/categorical treatment-coded). Requires
            ``route='seurat'``.
        overwrite : default False
            Bool. Required if the target layer already exists.
        inplace : default False
            Bool. ``True`` writes into the input.

        Returns
        -------
        Same type as ``data`` with the scaled layer.

        Examples
        --------
        >>> obj = obj.scale_data(source='layer:lognorm', mask_var='highly_variable', max_value=10, allow_dense=True)
        """
        from sctidy.pp.scanpy_workflow import scale_data
        result = scale_data(self, source=source, layer=layer, zero_center=zero_center, max_value=max_value, mask_var=mask_var, allow_dense=allow_dense, max_dense_bytes=max_dense_bytes, route=route, vars_to_regress=vars_to_regress, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def add_module_score(self, *, source=None, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1,
                       split_column=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """For each module, the pool genes are binned by mean expression; each module gene draws
        ``n_ctrl`` control genes without replacement from its own bin, and the score is mean(module
        genes) - mean(control genes) per cell. Missing module genes are dropped with a warning.
        Score columns are written to ``obs`` and the drawn controls to
        ``uns['sctidy']['module_score']['add_module_score']``.

        Method form of ``sctidy.pp.cell_cycle.add_module_score`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite values; the log-normalised source
            corresponds to Seurat ``slot='data'``. ``None`` picks the one source registered as
            natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none.
        features : required
            Nonempty mapping of output obs column name to a sequence of gene IDs. Each module needs
            at least one gene present in the source.
        pool : default None
            Sequence of feature IDs used as the control pool (all must exist, at least ``n_bins``
            of them); ``None`` uses all source features.
        n_bins : default 24
            Integer >= 2: number of mean-expression bins (Seurat ``nbin``).
        n_ctrl : default 100
            Integer >= 1: control genes drawn per module gene (Seurat ``ctrl``); must not exceed
            the bin size.
        random_seed : default 1
            Integer fitting a signed 32-bit R integer; used as R ``set.seed``, so the same seed
            reproduces Seurat's control genes.
        split_column : default None
            Optional obs column (no missing values); each group is scored separately in
            first-appearance order with one continuing RNG stream, mirroring Seurat v5 split
            layers.
        overwrite : default False
            Python bool. Must be ``True`` if an output column already exists.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with one score column per module in ``obs``.

        Examples
        --------
        >>> obj = obj.add_module_score(source='layer:lognorm', features={'t_cell_score': ['CD3E', 'CD3D', 'CD2']})
        """
        from sctidy.pp.cell_cycle import add_module_score
        result = add_module_score(self, source=source, features=features, pool=pool, n_bins=n_bins,
            n_ctrl=n_ctrl, random_seed=random_seed, split_column=split_column,
            overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def score_cell_cycle(self, *, source=None, species=None, s_genes=None, g2m_genes=None,
                         n_ctrl=None, n_bins=24, random_seed=1, split_column=None,
                         overwrite=False, inplace=False) -> 'sctidy_object':
        """Computes ``S_Score`` and ``G2M_Score`` with the module-score procedure and assigns
        ``Phase``: ``G1`` when both scores are negative, ``Undecided`` on a tie, otherwise the
        larger of ``S``/``G2M``. Controls are recorded in
        ``uns['sctidy']['module_score']['score_cell_cycle']``.

        Method form of ``sctidy.pp.cell_cycle.score_cell_cycle`` applied to this object.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'raw'`` or ``'layer:<key>'`` (log-normalised data, as Seurat
            ``slot='data'``). ``None`` picks the one source registered as natural-log1p normalized
            in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
            ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize);
            among several the object default (``set_default_source``) chooses, otherwise it raises,
            as it does when there is none.
        species : default None
            ``'human'`` or ``'mouse'``; selects the default gene lists. ``None`` uses the species
            recorded on the object (or its Ensembl gene IDs); a contradicting value raises.
        s_genes : default None
            S-phase gene IDs; ``None`` uses the species' default list.
        g2m_genes : default None
            G2/M-phase gene IDs; ``None`` uses the species' default list.
        n_ctrl : default None
            Integer >= 1 control genes per module gene; ``None`` uses ``min(len(s_genes),
            len(g2m_genes))`` as in Seurat.
        n_bins : default 24
            Integer >= 2: number of mean-expression bins.
        random_seed : default 1
            R ``set.seed`` value (signed 32-bit integer).
        split_column : default None
            Optional obs column for per-group scoring (Seurat v5 split layers).
        overwrite : default False
            Python bool. Must be ``True`` if ``S_Score``, ``G2M_Score`` or ``Phase`` exists.
        inplace : default False
            Python bool. ``True`` writes into the input and returns it.

        Returns
        -------
        Same type as ``data`` with ``S_Score``, ``G2M_Score`` and ``Phase`` in ``obs``.

        Examples
        --------
        >>> obj = obj.score_cell_cycle(source='layer:lognorm', species='human')
        """
        from sctidy.pp.cell_cycle import score_cell_cycle
        result = score_cell_cycle(self, source=source, species=species, s_genes=s_genes,
            g2m_genes=g2m_genes, n_ctrl=n_ctrl, n_bins=n_bins, random_seed=random_seed,
            split_column=split_column, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def run_pca(self, *, source=None, route=None, n_comps=30, mask_var=None, key_added='pca',
                random_seed=0, overwrite=False, inplace=False) -> 'sctidy_object':
        """Centred PCA (Scanpy ``pp.pca``) on an explicit source matrix: ``covariance_eigh`` on the
        Seurat route, ``arpack`` on the scanpy route (``route=None`` follows the workflow). Only
        ``mask_var`` features enter PCA; loadings of unselected features are exact zeros.
        Degenerate or constant data raise instead of being repaired.

        Method form of ``sctidy.pp.dimensionality.run_pca`` applied to this object.

        Parameters
        ----------
        source : default None
            Input matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'`` (raw must share the main var
            axis). ``None`` picks the one source registered as natural-log1p normalized in
            ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``); among
            several the object default (``set_default_source``) chooses, otherwise it raises, as it
            does when there is none.
        route : default None
            ``'seurat'`` (``covariance_eigh``) or ``'scanpy'`` (``arpack``); ``None`` follows the
            object's workflow (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else
            ``'seurat'``.
        n_comps : default 30
            Positive integer number of components; must be ``< min(n_obs, n_selected_features)``.
        mask_var : default None
            Name of a nonmissing bool var column selecting features (at least 2); ``None`` uses all
            features.
        key_added : default 'pca'
            Output name: scores in ``obsm['X_<key_added>']``, loadings in ``varm['PCs']`` (or
            ``varm[key_added]`` when not ``'pca'``), metadata in ``uns[key_added]``. Nonblank, no
            whitespace, not reserved.
        random_seed : default 0
            Integer seed in [0, 2**32-1].
        overwrite : default False
            Allow replacing existing outputs of this family.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        Object of the input type with PCA scores, loadings and ``uns[key_added]`` (variance,
        variance ratio, params); the operation is also recorded under
        ``uns['sctidy']['dimensionality']``. The PCA name becomes the default reduction
        (``uns['sctidy']['defaults']['reduction']``, read by ``build_neighbors(reduction=None)``)
        unless a reduction other than ``'pca'`` is recorded (an integrated embedding stays the
        default).

        Examples
        --------
        >>> obj = obj.run_pca(source='layer:scaled', n_comps=50, mask_var='highly_variable')
        """
        from sctidy.pp.dimensionality import run_pca
        result = run_pca(self, source=source, route=route, n_comps=n_comps, mask_var=mask_var, key_added=key_added, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def build_neighbors(self, *, route=None, reduction=None, dims=None, n_neighbors=None, key_added=None,
                        prune_snn=None, nn_method=None, random_seed=None, overwrite=False,
                        inplace=False) -> 'sctidy_object':
        """Neighbour graph from an explicit reduction: Scanpy ``pp.neighbors``
        (``route='scanpy'``) or Seurat ``FindNeighbors`` SNN (``route='seurat'``; Seurat's
        Annoy neighbours by default, exact with ``nn_method='rann'``). ``route=None`` follows the workflow (``set_workflow``);
        arguments of one route only raise for the other route. Single-cell data only.

        Method form of ``sctidy.pp.dimensionality.build_neighbors`` applied to this object.

        Parameters
        ----------
        route : default None
            ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        reduction : default None
            Lowercase reduction name resolved to an obsm key (``'pca'`` reads ``obsm['X_pca']``);
            storage keys such as ``'X_pca'`` are rejected. ``None`` uses the default reduction
            (``uns['sctidy']['defaults']['reduction']``, recorded by ``run_pca`` and the
            integration functions ``run_harmony``, ``run_fastmnn``, ``run_seurat_integration`` and
            ``run_samples_integration``) and raises when none is recorded or it no longer names one
            embedding.
        dims : default None
            Use the leading ``dims`` columns (Seurat ``dims = 1:dims``, Scanpy ``n_pcs``); ``None``
            uses all.
        n_neighbors : default None
            Neighbours including the cell itself; ``None`` uses 15 (``'scanpy'``, integer in [2,
            n_obs-1]) or 20 (``'seurat'`` ``k.param``; above the cell count it becomes ``n_cells -
            1`` with a warning, as Seurat).
        key_added : default None
            Graph name; ``None`` uses ``'neighbors'`` (``'scanpy'``) or ``'snn'`` (``'seurat'``).
        prune_snn : default None
            ``route='seurat'`` only: real in [0, 1); SNN weights below it are removed (Seurat
            ``prune.SNN``); ``None`` uses 1/15.
        nn_method : default None
            ``route='seurat'`` only: Seurat ``nn.method``; ``None`` uses ``'annoy'`` (Seurat's
            Annoy search, 50 trees, the same neighbours as Seurat); ``'rann'`` is exact Euclidean
            search.
        random_seed : default None
            ``route='scanpy'`` only: integer seed in [0, 2**32-1]; ``None`` uses 0. The Seurat
            route takes no seed (Seurat's Annoy search uses Annoy's fixed seed).
        overwrite : default False
            Allow replacing an existing graph.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        Object of the input type with the graph and its record.

        Examples
        --------
        >>> obj = obj.build_neighbors(route='seurat', reduction='pca', dims=30)
        """
        from sctidy.pp.dimensionality import build_neighbors
        result = build_neighbors(self, route=route, reduction=reduction, dims=dims,
            n_neighbors=n_neighbors, key_added=key_added, prune_snn=prune_snn,
            nn_method=nn_method, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def find_clusters(self, *, route=None, cluster_method=None, graph_key=None, resolutions=None,
                      random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None,
                      n_iter=None, group_singletons=None, leiden_method=None, overwrite=False,
                      inplace=False) -> 'sctidy_object':
        """Graph clustering at one or more resolutions: Scanpy Leiden/Louvain
        (``route='scanpy'``) or the port of Seurat ``FindClusters`` (``route='seurat'``; labels
        equal Seurat's for the same SNN graph and seed). Columns are
        ``[<cluster_prefix>_]<method>_<cluster_method>_res_<r>``; the last one becomes the active
        identity (Seurat ``FindClusters``). Arguments left ``None`` follow the workflow
        (``set_workflow``). Single-cell data only.

        Method form of ``sctidy.clustering.graph_clusters.find_clusters`` applied to this object.

        Parameters
        ----------
        route : default None
            ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        cluster_method : default None
            Algorithm of the route: ``'scanpy'`` takes ``'leiden'`` (``None``; igraph),
            ``'leiden_leidenalg'``, ``'louvain'`` (igraph multilevel) or ``'louvain_vtraag'``;
            ``'seurat'`` takes ``'louvain'`` (algorithm 1; ``None`` under the ``'seurat_default'``
            workflow), ``'louvain_mlr'`` (2), ``'slm'`` (3) or ``'leiden'`` (4; ``None`` under the
            other workflows). Leidenalg-based methods need leidenalg and ``'louvain_vtraag'`` needs
            louvain (both in the ``scanpy`` extra).
        graph_key : default None
            Graph to cluster: a Scanpy neighbors key (``'scanpy'``) or an ``obsp`` graph
            (``'seurat'``; only the strict lower triangle is read, as Seurat); ``None`` uses
            ``'neighbors'`` or ``'snn'``.
        resolutions : default None
            Positive number or nonempty sequence of unique positive numbers; ``None`` uses 1.0
            (``'scanpy'``, ``tl.leiden``) or 0.8 (``'seurat'``, ``FindClusters``).
        random_seed : default 0
            Integer seed shared by all resolutions: [0, 2**32-1] for ``'scanpy'`` ([0, 2**31-1] for
            ``'leiden_leidenalg'``/``'louvain_vtraag'``), a signed 32-bit integer for ``'seurat'``
            (Seurat ``random.seed``).
        cluster_prefix : default None
            Optional nonblank prefix without whitespace prepended to each column name.
        modularity_function : default None
            ``route='seurat'`` algorithms 1-3 only: ``1`` standard (``None``) or ``2`` alternative
            modularity (resolution <= 1).
        n_start : default None
            ``route='seurat'`` only: random starts (Seurat ``n.start``); ``None`` uses 10.
        n_iter : default None
            ``route='seurat'`` only: iterations per start (Seurat ``n.iter``); ``None`` uses 10.
        group_singletons : default None
            ``route='seurat'`` only: merge single-cell clusters into the most connected cluster
            (``None``, Seurat default) or, if False, label them ``'singleton'``.
        leiden_method : default None
            ``route='seurat'``, ``cluster_method='leiden'`` only (Seurat ``leiden_method``):
            ``'igraph'`` (weighted SNN, needs igraph) or ``'leidenbase'`` (Seurat's default;
            unweighted, needs leidenalg); ``None`` uses ``'leidenbase'`` under the
            ``'seurat_default'`` workflow and ``'igraph'`` otherwise.
        overwrite : default False
            Allow replacing existing columns with the same name.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        Object of the input type with categorical label columns, their records and the last column
        as active identity.

        Examples
        --------
        >>> obj = obj.find_clusters(route='seurat', resolutions=[0.5, 0.8])
        """
        from sctidy.clustering.graph_clusters import find_clusters
        return find_clusters(self, route=route, cluster_method=cluster_method,
            graph_key=graph_key, resolutions=resolutions, random_seed=random_seed,
            cluster_prefix=cluster_prefix, modularity_function=modularity_function,
            n_start=n_start, n_iter=n_iter, group_singletons=group_singletons,
            leiden_method=leiden_method, overwrite=overwrite, inplace=inplace)

    @single_threaded
    def run_scanpy_umap(self, *, neighbors_key=None, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False) -> 'sctidy_object':
        """Exploratory UMAP (Scanpy ``tl.umap``) on an existing neighbors graph, with random
        initialisation and 200 epochs. Single-cell data only.

        Method form of ``sctidy.pp.dimensionality.run_scanpy_umap`` applied to this object.

        Parameters
        ----------
        neighbors_key : default None
            Existing neighbors graph key (e.g. from ``build_neighbors``). ``None`` uses the one
            neighbors graph built by ``build_neighbors(route='scanpy')`` (``uns[<key>]`` with
            ``sctidy_kind`` ``'neighbors'`` and both ``obsp`` graphs present) and raises when the
            object holds none or several; Seurat SNN graphs are not considered.
        key_added : default 'umap'
            Writes ``obsm['X_<key_added>']`` and ``uns[key_added]``; must not overwrite the graph's
            source representation.
        min_dist : default 0.5
            Finite nonnegative real; must be ``<= spread``.
        spread : default 1.0
            Positive real.
        n_components : default 2
            Positive integer, at most ``n_obs - 2``.
        random_seed : default 0
            Integer seed in [0, 2**32-1].
        overwrite : default False
            Allow replacing existing outputs.
        inplace : default False
            Modify ``data`` instead of returning a copy.

        Returns
        -------
        Object of the input type with the UMAP embedding and metadata.

        Examples
        --------
        >>> obj = obj.run_scanpy_umap(neighbors_key='neighbors', min_dist=0.3)
        """
        from sctidy.pp.dimensionality import run_scanpy_umap
        result = run_scanpy_umap(self, neighbors_key=neighbors_key, key_added=key_added, min_dist=min_dist, spread=spread, n_components=n_components, random_seed=random_seed, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def run_seurat_umap(self, *, reduction='pca', dims=None, n_neighbors=30, n_components=2,
                        metric='cosine', n_epochs=None, learning_rate=1.0, min_dist=0.3, spread=1.0,
                        set_op_mix_ratio=1.0, local_connectivity=1, repulsion_strength=1.0,
                        negative_sample_rate=5, a=None, b=None, random_seed=42,
                        reduction_name='umap', overwrite=False, inplace=False) -> 'sctidy_object':
        """Seurat ``RunUMAP`` on an existing reduction, without rerunning neighbours or clustering
        (R ``rerun_seurat_umap.R``). A new ``random_seed`` changes the layout only; cluster labels
        stay as they are.

        Method form of ``sctidy.pp.snn_graph.run_seurat_umap`` applied to this object.

        Parameters
        ----------
        reduction : default 'pca'
            Reduction name (reads ``obsm['X_<reduction>']``); storage keys such as ``'X_pca'``
            raise.
        dims : default None
            Use the leading ``dims`` columns (Seurat ``dims = 1:dims``); ``None`` uses all; must be
            >= ``n_components``.
        n_neighbors : default 30
            Integer >= 2, at most the cell count (Seurat ``n.neighbors``).
        n_components : default 2
            Positive integer smaller than ``n_cells - 1``.
        metric : default 'cosine'
            Nonempty distance name passed to umap-learn.
        n_epochs : default None
            Positive integer; ``None`` gives 500 for <= 10000 cells, else 200.
        learning_rate : default 1.0
            Positive real.
        min_dist : default 0.3
            Nonnegative real, ``<= spread``.
        spread : default 1.0
            Positive real.
        set_op_mix_ratio : default 1.0
            Real in [0, 1].
        local_connectivity : default 1
            Positive real.
        repulsion_strength : default 1.0
            Positive real.
        negative_sample_rate : default 5
            Positive integer.
        a : default None
            Positive curve parameter; give together with ``b`` or leave both ``None``.
        b : default None
            Positive curve parameter; give together with ``a``.
        random_seed : default 42
            Integer in [0, 2**32) (Seurat ``seed.use``); optimisation runs single-threaded.
        reduction_name : default 'umap'
            Writes ``obsm['X_' + reduction_name]`` and ``uns[reduction_name]['params']`` (a, b).
        overwrite : default False
            Allow replacing existing outputs.
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        Object of the input type with the UMAP embedding and a record in
        ``uns['sctidy']['snn_clustering']['run_seurat_umap']``.

        Examples
        --------
        >>> obj = obj.run_seurat_umap(reduction='pca_harmony', dims=30, random_seed=7, reduction_name='umap_seed7')
        """
        from sctidy.pp.snn_graph import run_seurat_umap
        result = run_seurat_umap(
            self, reduction=reduction, dims=dims, n_neighbors=n_neighbors,
            n_components=n_components, metric=metric, n_epochs=n_epochs,
            learning_rate=learning_rate, min_dist=min_dist, spread=spread,
            set_op_mix_ratio=set_op_mix_ratio, local_connectivity=local_connectivity,
            repulsion_strength=repulsion_strength, negative_sample_rate=negative_sample_rate,
            a=a, b=b, random_seed=random_seed, reduction_name=reduction_name,
            overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def rerun_umap(self, *, random_seed=None, umap_key='umap', key_added=None, min_dist=None,
                   spread=None, overwrite=False, inplace=False) -> 'sctidy_object':
        """Recompute an existing UMAP from its recorded input and arguments with a new seed.

        Method form of ``sctidy.workflows.samples_workflow.rerun_umap`` applied to this object.

        Parameters
        ----------
        random_seed : default None
            New integer seed; ``None`` keeps the recorded seed.
        umap_key : default 'umap'
            UMAP to recompute (``obsm['X_<umap_key>']``), without the ``X_`` prefix.
        key_added : default None
            Output name; ``None`` replaces ``umap_key``, another name keeps both layouts.
        min_dist : default None
            New UMAP ``min_dist``; ``None`` keeps the recorded value.
        spread : default None
            New UMAP ``spread``; ``None`` keeps the recorded value.
        overwrite : default False
            Bool; allow replacing an existing ``key_added`` output (replacing ``umap_key`` itself
            needs no flag).
        inplace : default False
            Modify this object instead of returning a copy.

        Returns
        -------
        Object of the input type with the recomputed UMAP and a record in
        ``uns['sctidy']['workflows']['rerun_umap']``.

        Examples
        --------
        >>> obj = obj.rerun_umap(random_seed=7, key_added='umap_seed7')
        """
        from sctidy.workflows.samples_workflow import rerun_umap
        result = rerun_umap(self, random_seed=random_seed, umap_key=umap_key, key_added=key_added,
                            min_dist=min_dist, spread=spread, overwrite=overwrite, inplace=inplace)
        return self if inplace else result

    @single_threaded
    def plot_topic_regulatory_map(self, *, state_column, topics_key='topic_activity', edges, state_topics,
            cloud_states=None, topic_tags=None, reduction='umap', score_cutoff=0.25, n_top_cells=5000,
            min_node_distance=None, topic_colors=None, state_colors=None, ring_colors=None, cloud_colors=None,
            point_size=0.35, point_alpha=0.22, cloud_size=0.45, cloud_alpha=0.14, node_size=175,
            source_node_size=245, row_titles=None, panel_labels=None, show_legend=True, title=None,
            figsize=None, show=True, save=None, dpi=300):
        """Topic regulatory map of this object with TAP/TRS rows and per-state topic legends.

        Method form of plot_topic_regulatory_map applied to this object.

        Parameters
        ----------
        state_column : required
            Existing ``obs`` column with string or string-categorical state labels.
        topics_key : default 'topic_activity'
            Key in ``obsm`` holding an ``obs``-aligned pandas DataFrame of finite real topic
            activities with unique non-empty string columns.
        edges : required
            ``pandas.DataFrame`` with columns ``source_topic``, ``target_topic``, ``sig_TAP``,
            ``TAP_scaled``, ``sig_TRS``, ``TRS_scaled``: known topic names, no duplicate pairs,
            binary ``sig_*`` flags and finite real scores.
        state_topics : required
            Non-empty mapping from observed state labels to ordered topic lists; topics must be
            disjoint across states.
        cloud_states : default None
            Optional mapping from states to observed label lists drawn as the per-panel cloud;
            defaults to the state's own cells.
        topic_tags : default None
            Optional mapping from topic to ``{label: colour}`` or a sequence of ``(label, colour)``
            pairs; labels must be unique per topic.
        reduction : default 'umap'
            Embedding name resolved in ``obsm`` (``'umap'`` reads ``obsm['X_umap']``; ndarray,
            sparse or index-aligned DataFrame).
        score_cutoff : default 0.25
            Finite real cutoff in [0, 1); edges must exceed it and the width scale is ``(score -
            cutoff) / (1 - cutoff)``.
        n_top_cells : default 5000
            Positive integer number of top-activity cells whose median defines each topic node.
        min_node_distance : default None
            Non-negative finite minimum node separation in embedding units; ``None`` uses 5% of the
            smaller padded axis span.
        topic_colors : default None
            Optional mapping from topic name to Matplotlib colour; defaults fill topics in state
            order then unassigned topics from ``TOPIC_REGULATORY_PALETTE``.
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
            Two strings (an empty or ``None`` entry hides that title); ``None`` uses the TAP and
            TRS titles.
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
        one plotnine ``ggplot`` that accepts ``+ theme(...)`` (as ``plot_topic_regulatory_map``).

        Examples
        --------
        >>> fig = obj.plot_topic_regulatory_map(state_column='cell_state', edges=edges, state_topics=groups, show=False)
        """
        from sctidy.plotting.topic_regulatory_map import plot_topic_regulatory_map
        return plot_topic_regulatory_map(self, state_column=state_column, topics_key=topics_key, edges=edges,
            state_topics=state_topics, cloud_states=cloud_states, topic_tags=topic_tags, reduction=reduction,
            score_cutoff=score_cutoff, n_top_cells=n_top_cells, min_node_distance=min_node_distance,
            topic_colors=topic_colors, state_colors=state_colors, ring_colors=ring_colors, cloud_colors=cloud_colors,
            point_size=point_size, point_alpha=point_alpha, cloud_size=cloud_size, cloud_alpha=cloud_alpha,
            node_size=node_size, source_node_size=source_node_size, row_titles=row_titles, panel_labels=panel_labels,
            show_legend=show_legend, title=title, figsize=figsize, show=show, save=save, dpi=dpi)

    @single_threaded
    def plot_embedding(self, *, reduction='umap', color=None, components=(0, 1), palette=None,
                       na_color='#bdbdbd', point_size=8.0, point_alpha=0.8, ax=None,
                       color_values=None, title=None, axis_labels=True, legend_position='right',
                       figsize=None, show=True, save=None, dpi=300):
        """Scatter plot of two embedding components, optionally coloured by an ``obs`` column.

        Method form of ``sctidy.plotting.visualization.plot_embedding`` applied to this object.

        Parameters
        ----------
        reduction : default 'umap'
            Embedding name resolved in ``obsm`` (``'umap'`` reads ``obsm['X_umap']``; ndarray,
            sparse or index-aligned DataFrame).
        color : default None
            Optional existing ``obs`` column; ``None`` draws uniform points.
        components : default (0, 1)
            Two distinct zero-based integer components.
        palette : default None
            Dict whose keys exactly match the observed discrete labels; only for discrete ``color``
            (default: the global default categorical palette, ``'hue'`` unless changed with
            ``set_default_palette``; ``uns`` palettes are never used).
        na_color : default '#bdbdbd'
            Valid Matplotlib colour for missing values.
        point_size : default 8.0
            Positive finite marker size.
        point_alpha : default 0.8
            Point alpha in [0, 1].
        ax : default None
            Optional Matplotlib ``Axes`` to draw on. A ggplot cannot draw into existing Axes, so
            the same points are then drawn with Matplotlib and this ``Axes`` is returned.
        color_values : default None
            Partial observed-label mapping (the global default categorical palette fills gaps,
            ``'hue'`` unless changed with ``set_default_palette``) or one color per observed
            category in order. Excludes palette and continuous data.
        title : default None
            String heading. None preserves the default.
        axis_labels : default True
            Set False to hide axis labels, tick marks and tick text.
        legend_position : default 'right'
            One of right, left, top, bottom or none.
        figsize : default None
            Positive finite (width, height) tuple in inches. None keeps the default.
        show : default True
            Display once after optional export.
        save : default None
            Matplotlib image path (PNG, PDF, SVG). None skips export.
        dpi : default 300
            Positive finite export resolution in dots per inch.

        Returns
        -------
        plotnine ``ggplot`` that accepts ``+ theme(...)``; the supplied ``Axes`` when ``ax`` is
        given (as ``plot_embedding``).

        Examples
        --------
        >>> fig = obj.plot_embedding(reduction='umap', color='seurat_louvain_res_0_5')
        >>> result = obj.plot_embedding(color='celltype', show=False, save='plot_embedding.png')
        """
        from sctidy.plotting.visualization import plot_embedding
        return plot_embedding(self, reduction=reduction, color=color, components=components,
            palette=palette, na_color=na_color, point_size=point_size, point_alpha=point_alpha, ax=ax,
            color_values=color_values, title=title, axis_labels=axis_labels,
            legend_position=legend_position, figsize=figsize, show=show, save=save, dpi=dpi)

    @single_threaded
    def plot_feature(self, *, reduction='umap', source=None, feature, components=(0, 1), cmap='viridis',
                     na_color='#bdbdbd', point_size=8.0, point_alpha=0.8, ax=None, feature_label=None,
                     expression_colors=None, expression_range=None, title=None, axis_labels=True,
                     legend_position='right', figsize=None, show=True, save=None, dpi=300):
        """Embedding points coloured by one feature from an explicit source, values unchanged.

        Method form of ``sctidy.plotting.visualization.plot_feature`` applied to this object.

        Parameters
        ----------
        reduction : default 'umap'
            Embedding name resolved in ``obsm`` (``'umap'`` reads ``obsm['X_umap']``).
        source : default None
            Explicit expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None`` picks the
            one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        feature : required
            Non-empty exact feature ID.
        components : default (0, 1)
            Two distinct zero-based integer components.
        cmap : default 'viridis'
            Matplotlib colormap name or ``Colormap``.
        na_color : default '#bdbdbd'
            Valid Matplotlib colour for missing values.
        point_size : default 8.0
            Positive finite marker size.
        point_alpha : default 0.8
            Point alpha in [0, 1].
        ax : default None
            Optional Matplotlib ``Axes`` to draw on. A ggplot cannot draw into existing Axes, so
            the same points are then drawn with Matplotlib and this ``Axes`` is returned.
        feature_label : default None
            Optional column on the source feature axis used for display text only; missing or blank
            values fall back to the ID.
        expression_colors : default None
            Colormap name, object or at least two colors. Overrides cmap.
        expression_range : default None
            Finite increasing (low, high) tuple for display clipping only.
        title : default None
            String heading. None preserves the default.
        axis_labels : default True
            Set False to hide axis labels, tick marks and tick text.
        legend_position : default 'right'
            One of right, left, top, bottom or none.
        figsize : default None
            Positive finite (width, height) tuple in inches. None keeps the default.
        show : default True
            Display once after optional export.
        save : default None
            Matplotlib image path (PNG, PDF, SVG). None skips export.
        dpi : default 300
            Positive finite export resolution in dots per inch.

        Returns
        -------
        plotnine ``ggplot`` that accepts ``+ theme(...)``; the supplied ``Axes`` when ``ax`` is
        given (as ``plot_feature``).

        Examples
        --------
        >>> fig = obj.plot_feature(reduction='umap', source='layer:lognorm', feature='CD3E')
        >>> result = obj.plot_feature(source='X', feature='CD3E', show=False, save='plot_feature.png')
        """
        from sctidy.plotting.visualization import plot_feature
        return plot_feature(self, reduction=reduction, source=source, feature=feature,
            components=components, cmap=cmap, na_color=na_color, point_size=point_size, point_alpha=point_alpha,
            ax=ax, feature_label=feature_label,
            expression_colors=expression_colors, expression_range=expression_range, title=title,
            axis_labels=axis_labels, legend_position=legend_position, figsize=figsize, show=show,
            save=save, dpi=dpi)

    @single_threaded
    def plot_qc_overview(self, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'),
                         log_columns=('nFeature_RNA', 'nCount_RNA'), sqrt_columns=('pct_mt',),
                         thresholds=None, batch_column='sample_id', scatter_x='nCount_RNA',
                         scatter_y='nFeature_RNA', color_column='pct_mt', title=None,
                         metric_limits=None, raw_limits=None, bins=50, point_size=0.3,
                         point_alpha=0.5,
            axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300):
        """One row of QC panels (metric distributions and a scatter), as R ``plot_qc_overview``.

        Method form of ``sctidy.qc.plotting.plot_qc_overview`` applied to this object.

        Parameters
        ----------
        qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
            Sequence of unique numeric obs columns, one raw-scale distribution panel each.
        log_columns : default ('nFeature_RNA', 'nCount_RNA')
            Columns drawn on log10(x + 1) in the scatters.
        sqrt_columns : default ('pct_mt',)
            Long-tailed columns: drawn on a square-root axis with raw-value tick labels in the
            scatters, and their distribution panel x axis is always cut at max(Q3 + 3 IQR, cutoffs)
            plus 5%; ignored for columns in ``log_columns``, absent from ``obs`` or with negative
            values. ``None`` or ``()`` keeps the raw scatter scale; other distribution panels are
            still cut when they have a long tail.
        thresholds : default None
            ``None`` (no lines), the ``thresholds`` table returned by ``filter_qc_mad`` /
            ``run_qc_report``, or ``{metric: (min, max)}`` on the raw scale (``None`` = no bound).
        batch_column : default 'sample_id'
            Obs column; one density curve (and cutoff line colour) per batch. ``None`` draws one
            curve for all cells; a column absent from ``obs`` raises.
        scatter_x : default 'nCount_RNA'
            Numeric obs column for the scatter x axis.
        scatter_y : default 'nFeature_RNA'
            Numeric obs column for the first scatter y axis.
        color_column : default 'pct_mt'
            Numeric obs column on the y axis of the second scatter (with a linear fit and
            correlations); that scatter is skipped when the column is absent, ``None``, or equal to
            ``scatter_x``/``scatter_y``.
        title : default None
            Optional figure title (shown with the cell count above the first scatter).
        metric_limits : default None
            Optional ``{column: (min, max)}`` axis ranges on the plotted (scatter) scale, used to
            share axes between a before and an after figure; distribution panels not in
            ``raw_limits`` use the same ranges converted back to raw units.
        raw_limits : default None
            Optional ``{column: (min, max)}`` x ranges of the distribution panels in raw units, to
            share the cut ranges between a before and an after figure; ``None`` cuts
            ``sqrt_columns`` and every long-tailed metric from this figure's data and cutoffs;
            ``{}`` draws every panel over its full range.
        bins : default 50
            Positive number of histogram bins.
        point_size : default 0.3
            Scatter point size (>= 0).
        point_alpha : default 0.5
            Scatter point transparency in (0, 1].
        axis_labels : default True
            Set to False to hide axis titles, ticks and tick labels without changing limits.
        legend_position : default 'right'
            Position of visible legends (right, left, top, bottom or none). Only the final batch
            guide is moved. Other panel guides remain hidden.
        figsize : default None
            Optional positive finite (width, height) tuple in inches for the entire figure.
        show : default True
            Display once after any save. False returns the plot without display.
        save : default None
            Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
        dpi : default 300
            Positive finite resolution for saving only.

        Returns
        -------
        plotnine figure (as ``plot_qc_overview``).

        Examples
        --------
        >>> fig = obj.plot_qc_overview()
        >>> fig = obj.plot_qc_overview(show=False, save='figure.png')
        """
        from sctidy.qc.plotting import plot_qc_overview
        return plot_qc_overview(self, qc_columns=qc_columns, log_columns=log_columns,
            sqrt_columns=sqrt_columns, thresholds=thresholds, batch_column=batch_column,
            scatter_x=scatter_x, scatter_y=scatter_y, color_column=color_column, title=title,
            metric_limits=metric_limits, raw_limits=raw_limits, bins=bins, point_size=point_size,
            point_alpha=point_alpha,
                axis_labels=axis_labels, legend_position=legend_position, figsize=figsize, show=show, save=save, dpi=dpi)

    @single_threaded
    def plot_annotated_heatmap(self, *, features, sort_by, source=None, annotation_columns=None,
                               annotation_colors=None, limits=(-2, 0, 2), colors=('#4575b4',
                               'white', '#d73027'), cluster_rows=False, cluster_columns=False,
                               show_column_names=False, row_font_size=12,
                               title=None, axis_labels=True, legend_position='right', figsize=None,
                               show=True, save=None, dpi=300):
        """Cells ordered by ``sort_by`` with annotation bars, as ComplexHeatmap.

        Method form of ``sctidy.annotation.annotated_heatmap.plot_annotated_heatmap`` applied to this object.

        Parameters
        ----------
        features : required
            Feature name or sequence of names (heatmap rows), de-duplicated in order; absent
            features are dropped with a warning and none present is an error.
        sort_by : required
            ``obs`` column or columns ordering cells (later columns break ties, missing values
            last, ties keep ``obs`` order); columns must be numeric, bool, string or categorical.
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'``; numeric, no infinite values. Seurat defaults
            to ``scale.data``. ``None`` uses ``'layer:scaled'`` (the ``scale_data`` output) and
            raises when that layer is absent; counts or log1p values are never substituted.
        annotation_columns : default None
            ``obs`` column or columns drawn as top annotation bars (R ``anno.var``); numeric
            columns use a three-colour ramp at (min, median, max), others one colour per present
            level; missing values are grey.
        annotation_colors : default None
            R ``anno.colors``: a mapping keyed by annotation column or a sequence with one entry
            per column; ``None`` entries use defaults (blue-white-red numeric; the global default
            categorical palette for categorical bars, ``'hue'`` unless changed with
            ``set_default_palette``). Numeric columns need three colours; categorical colours are
            assigned to levels by position. Requires ``annotation_columns``.
        limits : default (-2, 0, 2)
            Finite numeric body colour breakpoints (R ``hm.limit``); same length as ``colors``, at
            least two distinct values.
        colors : default ('#4575b4', 'white', '#d73027')
            Body colours (R ``hm.colors``); semi-transparent colours are not supported.
        cluster_rows : default False
            Cluster features (euclidean, complete linkage, dendrogram reordered by negative row
            means) and draw the dendrogram; requires no missing values.
        cluster_columns : default False
            Cluster cells the same way (overrides ``sort_by``) and draw the dendrogram; requires no
            missing values.
        show_column_names : default False
            Bool; draw cell names under the body.
        row_font_size : default 12
            Positive finite font size of the feature names.
        title : default None
            String heading. None preserves the default.
        axis_labels : default True
            Set False to hide axis labels, tick marks and tick text.
        legend_position : default 'right'
            One of right, left, top, bottom or none.
        figsize : default None
            Positive finite (width, height) tuple in inches. None keeps the default.
        show : default True
            Display once after optional export.
        save : default None
            Image path (PNG, PDF, SVG); missing directories are created. None skips export.
        dpi : default 300
            Positive finite export resolution in dots per inch.

        Returns
        -------
        ``plotnine.ggplot`` (as ``plot_annotated_heatmap``); append ``+ theme(...)`` to change its
        size or style.

        Examples
        --------
        >>> fig = obj.plot_annotated_heatmap(features=['CD3E', 'LYZ'], sort_by='seurat_louvain_res_0_5', source='layer:scaled')
        >>> result = obj.plot_annotated_heatmap(features=['CD3E'], source='X', sort_by='celltype', show=False, save='plot_annotated_heatmap.png')
        >>> from plotnine import theme
        >>> obj.plot_annotated_heatmap(features=['CD3E'], source='X', sort_by='celltype') + theme(figure_size=(10, 10))
        """
        from sctidy.annotation.annotated_heatmap import plot_annotated_heatmap
        return plot_annotated_heatmap(self._adata, features=features, sort_by=sort_by,
            source=source, annotation_columns=annotation_columns,
            annotation_colors=annotation_colors, limits=limits, colors=colors,
            cluster_rows=cluster_rows, cluster_columns=cluster_columns,
            show_column_names=show_column_names, row_font_size=row_font_size,
            title=title, axis_labels=axis_labels, legend_position=legend_position,
            figsize=figsize, show=show, save=save, dpi=dpi)

    @single_threaded
    def plot_expression_violin(self, features, groupby=None, comparisons=None, *,
                               sample_metadata=None, source=None, group_order=None,
                               plot_n_columns=None, point_size=None, p_value_label_offset=None,
                               random_seed=42, color_values=None, gene_column=None,
                               sample_column=None, log_transform=None, feature_aliases=None,
                               row_names=None, sample_names=None, facet_column=None,
                               facet_n_columns=None):
        """Violin plots of features by group, with optional comparisons, as R ``plot_expression_violin``.

        Method form of ``sctidy.plotting.expression_violin.plot_expression_violin`` applied to this object.

        Parameters
        ----------
        features : required
            Unique feature IDs.
        groupby : default None
            Group column (``obs`` for cells and bulk objects, ``sample_metadata`` for bulk tables).
            ``None`` uses the active identity for cells (``uns['sctidy']['defaults']['idents']``,
            set by ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when
            none is recorded; bulk objects and bulk tables have no active identity and require it
            (R's default ``'groups_'`` is not assumed).
        comparisons : default None
            Unique unordered group pairs; required for bulk, optional for cells.
        sample_metadata : default None
            Bulk tables only: sample metadata ``DataFrame``; must be ``None`` for objects (a bulk
            object uses its ``obs``).
        source : default None
            Objects only. Cells: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'``; ``None`` picks
            the one registered natural-log1p source. Bulk object: ``'X'`` or ``'layer:<key>'``;
            ``None`` takes the source registered with its ``value_type`` (``'layer:counts'`` for
            counts, else ``'X'``). Must be ``None`` for bulk tables.
        group_order : default None
            Groups to place first in this order.
        plot_n_columns : default None
            Plots per row; ``None`` gives at most 3 (cells), 5 (bulk) or ``min(n, 5)`` (faceted
            bulk).
        point_size : default None
            Jitter point size; ``None`` gives 0.02 (cells) or 1.0 (bulk).
        p_value_label_offset : default None
            Label offset; ``None`` gives 0.03 (cells) or 0.12 (bulk).
        random_seed : default 42
            Seed for the local plot jitter.
        color_values : default None
            Mapping group -> colour or a colour sequence in final group order; ``None`` keeps R
            defaults.
        gene_column : default None
            Bulk tables only: gene ID column name or zero-based position; ``None`` is R's first
            column (``0``). Must be ``None`` for objects.
        sample_column : default None
            Bulk tables only: metadata sample ID column; ``None`` is R's ``'sample_id'``. Must be
            ``None`` for objects.
        log_transform : default None
            Bulk only: apply ``log2(x+1)``; ignored for cells. ``None`` is ``True`` for bulk tables
            (R default); for a bulk object it follows the registered ``value_type`` of the source:
            ``counts``, ``tpm``, ``fpkm`` -> ``True``, ``log_expression`` -> ``False``, ``protein``
            (stored linear or log) or an unregistered source raises. ``True`` on ``log_expression``
            raises.
        feature_aliases : default None
            Bulk only: mapping requested -> actual feature IDs.
        row_names : default None
            Bulk NumPy input only: gene IDs.
        sample_names : default None
            Bulk NumPy input only: sample IDs.
        facet_column : default None
            Optional categorical metadata column for faceted plots and per-facet tests.
        facet_n_columns : default None
            Positive integer facet panels per row.

        Returns
        -------
        figure (as ``plot_expression_violin``).

        Examples
        --------
        >>> fig = obj.plot_expression_violin(['CD3E'], groupby='seurat_louvain_res_0_5', source='layer:lognorm')
        """
        from sctidy.plotting.expression_violin import plot_expression_violin
        return plot_expression_violin(self, features, groupby, comparisons,
            sample_metadata=sample_metadata, source=source, group_order=group_order,
            plot_n_columns=plot_n_columns, point_size=point_size,
            p_value_label_offset=p_value_label_offset, random_seed=random_seed,
            color_values=color_values, gene_column=gene_column, sample_column=sample_column,
            log_transform=log_transform, feature_aliases=feature_aliases, row_names=row_names,
            sample_names=sample_names, facet_column=facet_column, facet_n_columns=facet_n_columns)

    @single_threaded
    def summarize_expression(self, *, source=None, features, groupby=None, groups=None,
                             expression_threshold=0.0, missing_groups='error', statistics=None,
                             sample_column=None, nonzero_only=False):
        """Per-group expression summary table (mean, percentage expressing, ...) of selected features.

        Method form of ``sctidy.plotting.visualization.summarize_expression`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None`` picks the source
            registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
            ``X``, else the only counts source (the object default from ``set_default_source``
            chooses among several); it raises when there is none.
        features : required
            Non-empty sequence of unique feature IDs, matched exactly on the source feature axis.
        groupby : default None
            Existing ``obs`` column of string or string-categorical labels. ``None`` uses the
            active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        groups : default None
            Optional non-empty sequence of unique groups to report, in the given order; unknown
            groups raise.
        expression_threshold : default 0.0
            Finite real threshold for ``pct_expressing`` (values strictly above it); negative
            values are allowed.
        missing_groups : default 'error'
            ``'error'`` raises on cells with missing group or sample labels; ``'exclude'`` drops
            them with a warning.
        statistics : default None
            Value columns in the requested order from ``'mean'``, ``'median'``, ``'sd'``,
            ``'min'``, ``'max'``, ``'q25'``, ``'q75'``, ``'sum'``, ``'pct_expressing'``; ``None``
            means ``('mean', 'pct_expressing')``.
        sample_column : default None
            Existing ``obs`` column of sample IDs; when given, rows are group x sample x feature
            and every statistic is computed within one sample.
        nonzero_only : default False
            Bool; value statistics (not ``pct_expressing``) use only non-zero valid values.

        Returns
        -------
        ``sctidy_plot_table`` (the ``summarize_expression`` table).

        Examples
        --------
        >>> fig = obj.summarize_expression(source='layer:lognorm', features=['CD3E'], groupby='seurat_louvain_res_0_5').plot_expression_summary(feature='CD3E')
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.plotting.visualization import summarize_expression
        return make_plot_data(summarize_expression(self, source=source, features=features,
            groupby=groupby, groups=groups, expression_threshold=expression_threshold,
            missing_groups=missing_groups, statistics=statistics, sample_column=sample_column,
            nonzero_only=nonzero_only), 'summarize_expression')

    @single_threaded
    def aggregate_pseudobulk(self, *, sample_column=None, groupby=None, source=None, samples=None,
                             groups=None, min_cells=1, missing='error'):
        """Method form of ``sctidy.stats.sample_analysis.aggregate_pseudobulk`` applied to this object.

        Parameters
        ----------
        sample_column : default None
            ``obs`` column of nonempty string sample IDs. ``None`` uses the default sample column
            (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
            else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
            ``obs``; it raises when there is none or several.
        groupby : default None
            ``obs`` column of nonempty string group labels. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        source : default None
            Count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; must be finite nonnegative
            integers representable in int64. ``None`` picks the source registered as raw counts in
            ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
            source (the object default from ``set_default_source`` chooses among several); it
            raises when there is none.
        samples : default None
            Optional DataFrame with ``sample_id`` covering every ``obs`` sample; its columns become
            pseudobulk ``obs`` covariates.
        groups : default None
            Optional list of groups to aggregate; ``None`` uses all.
        min_cells : default 1
            Positive integer minimum number of cells for a sample x group to be included.
        missing : default 'error'
            ``'error'`` rejects missing group labels; ``'drop'`` ignores those cells.

        Returns
        -------
        ``sctidy_object`` with one observation per included sample x group (IDs ``pb000001``, ...),
        ``obs`` with sample covariates, ``group`` and support counts, source ``var``, ``X``
        registered as raw counts in ``uns['sctidy']['sources']`` (so ``source=None`` in
        ``run_pseudobulk_de`` finds it), and ``uns['sctidy']['pseudobulk']`` recording parameters
        and the full ``support`` table (including excluded combinations). A species recorded on the
        input is copied to ``uns['sctidy']['species']``.

        Examples
        --------
        >>> pseudobulk = obj.aggregate_pseudobulk(sample_column='sample', groupby='celltype', source='layer:counts', min_cells=10)
        """
        from sctidy.stats.sample_analysis import aggregate_pseudobulk
        return aggregate_pseudobulk(self, sample_column=sample_column, groupby=groupby, source=source, samples=samples, groups=groups, min_cells=min_cells, missing=missing)

    @single_threaded
    def summarize_composition(self, *, sample_column=None, groupby=None, samples=None, groups=None,
                              denominator='all', missing='error'):
        """Sample x group composition table (counts and proportions).

        Method form of ``sctidy.stats.sample_analysis.summarize_composition`` applied to this object.

        Parameters
        ----------
        sample_column : default None
            ``obs`` column of nonempty string sample IDs (no missing values). ``None`` uses the
            default sample column (``uns['sctidy']['defaults']['sample']``, set by
            ``set_default_sample`` or on reading), else the only one of ``sample_id``, ``sample``,
            ``orig.ident``, ``orig_ident`` in ``obs``; it raises when there is none or several.
        groupby : default None
            ``obs`` column of nonempty string group labels (e.g. cell types). ``None`` uses the
            active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
            ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
        samples : default None
            Optional DataFrame with a ``sample_id`` column covering every ``obs`` sample (may add
            samples and covariate columns, which are carried to the output; reserved output names
            are rejected). ``None`` uses the observed samples.
        groups : default None
            Optional list of observed (or declared categorical) groups to report; ``None`` reports
            all.
        denominator : default 'all'
            ``'all'`` divides by all cells of the sample; ``'labeled'`` divides by cells with a
            nonmissing group label.
        missing : default 'error'
            ``'error'`` rejects missing group labels; ``'drop'`` ignores missing group labels
            (cells stay in ``n_total``).

        Returns
        -------
        ``sctidy_plot_table`` (the ``summarize_composition`` table).

        Examples
        --------
        >>> fig = obj.summarize_composition(sample_column='sample_id', groupby='seurat_louvain_res_0_5').plot_composition()
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.stats.sample_analysis import summarize_composition
        return make_plot_data(summarize_composition(self, sample_column=sample_column,
            groupby=groupby, samples=samples, groups=groups, denominator=denominator,
            missing=missing), 'summarize_composition')

    @single_threaded
    def run_samples_clustering(self, *, route=None, reduction='pca_harmony', dims=30,
                               resolutions=None, resolution_start=0.1, resolution_end=0.9,
                               resolution_step=0.1, random_seed=42, cluster_prefix=None,
                               default_resolution=None, umap_min_dist=None, n_neighbors=None,
                               spread=None, cluster_method=None, leiden_method=None, overwrite=False,
                               inplace=False) -> 'sctidy_object':
        """Neighbour graph, clustering at a grid of resolutions and UMAP, as the Seurat workflow
        (``FindNeighbors``, ``FindClusters``, ``RunUMAP``); one label column per resolution.

        Method form of ``sctidy.workflows.samples_workflow.run_samples_clustering`` applied to this object.

        Parameters
        ----------
        route : default None
            ``'seurat'`` (SNN graph, Seurat FindClusters, Seurat RunUMAP) or ``'scanpy'`` (scanpy
            neighbours, scanpy Leiden/Louvain, scanpy UMAP); ``None`` follows the object's workflow
            (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
        reduction : default 'pca_harmony'
            Lowercase reduction name (``'pca_harmony'`` reads ``obsm['X_pca_harmony']``).
        dims : default 30
            Positive integer; the leading ``dims`` columns are used (Seurat ``dims = 1:dims``).
        resolutions : default None
            Optional explicit sequence of unique positive resolutions; ``None`` builds the R grid
            from ``resolution_start``, ``resolution_end`` and ``resolution_step``.
        resolution_start : default 0.1
            Nonnegative first resolution of the grid (zero is dropped).
        resolution_end : default 0.9
            Last resolution of the grid (>= ``resolution_start``).
        resolution_step : default 0.1
            Positive grid step.
        random_seed : default 42
            Integer in [0, 2**31-1] for graph, clustering and UMAP.
        cluster_prefix : default None
            Optional prefix prepended to the label columns (R renames the columns instead).
        default_resolution : default None
            Resolution whose labels become the active identity (match within 1e-10); a value
            matching none warns, as in R; ``None`` keeps the last resolution.
        umap_min_dist : default None
            Positive UMAP ``min_dist``; ``None`` uses 0.3 (``'seurat'``) or 0.5 (``'scanpy'``).
        n_neighbors : default None
            ``route='scanpy'`` only: integer in [2, n_cells-1]; ``None`` uses ``min(15, n_cells -
            1)``.
        spread : default None
            ``route='scanpy'`` only: positive UMAP spread (>= ``umap_min_dist``); ``None`` uses
            1.0.
        cluster_method : default None
            Clustering algorithm; ``None`` uses the workflow's choice. ``route='seurat'``:
            ``'louvain'`` (``'seurat_default'`` workflow), ``'louvain_mlr'``, ``'slm'`` or
            ``'leiden'`` (Seurat algorithms 1-4; the other workflows). ``route='scanpy'``:
            ``'leiden'`` (default), ``'leiden_leidenalg'``, ``'louvain'`` or ``'louvain_vtraag'``
            (the last needs the ``louvain`` package).
        leiden_method : default None
            ``route='seurat'``, ``cluster_method='leiden'`` only (Seurat ``leiden_method``):
            ``'igraph'`` (weighted SNN, columns ``seurat_leiden_igraph_res_<r>``) or
            ``'leidenbase'`` (Seurat's default; unweighted, needs leidenalg); ``None`` uses
            ``'leidenbase'`` under the ``'seurat_default'`` workflow and ``'igraph'`` otherwise.
        overwrite : default False
            Bool; allow replacing existing graphs, label columns and UMAP of an earlier run.
        inplace : default False
            Bool; modify and return ``data``.

        Returns
        -------
        ``sctidy_object`` with the neighbour graph, one label column per resolution,
        ``obsm['X_umap']`` and the active identity (this object when ``inplace=True``).

        Examples
        --------
        >>> clustered = integrated.run_samples_clustering(reduction='pca_harmony', dims=30)
        """
        from sctidy.workflows.samples_workflow import run_samples_clustering
        result = run_samples_clustering(
            self, route=route, reduction=reduction, dims=dims, resolutions=resolutions,
            resolution_start=resolution_start, resolution_end=resolution_end,
            resolution_step=resolution_step, random_seed=random_seed,
            cluster_prefix=cluster_prefix, default_resolution=default_resolution,
            umap_min_dist=umap_min_dist, n_neighbors=n_neighbors, spread=spread,
            cluster_method=cluster_method, leiden_method=leiden_method, overwrite=overwrite,
            inplace=inplace)
        return self if inplace else result

    @single_threaded
    def find_all_markers(self, *, source=None, groupby=None, route=None, features=None, groups=None,
                       logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None,
                       max_cells_per_ident=None, random_seed=None, min_cells_group=3,
                       return_thresh=None, pseudocount=None, base=None, test=None,
                       adjusted_p_value_cutoff=None, final_min_log2_fc=None,
                       final_min_pct_in_group=None, final_min_pct_difference=None,
                       exclude_qc_genes=None, exclude_ensembl=None, top_n=None,
                       sample_column=None, gene_symbol_column=None):
        """route='seurat': Seurat FindAllMarkers port (test 'wilcox' via presto, 't' or 'LR'); 'scanpy': Scanpy Wilcoxon, post-ranking filters.

        Parameters
        ----------
        source : default None
            Expression matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'``; its feature IDs and order
            must equal the main ``var_names``. ``None`` picks the one source registered as
            natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none. A source registered as raw
            counts (``X`` and ``layers['counts']`` as loaded) raises.
        groupby : default None
            ``obs`` column with the identities to test. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        route : default None
            ``'seurat'`` or ``'scanpy'``; the two are different algorithms with non-interchangeable
            statistics. ``None`` follows the object's workflow (``set_workflow``): ``'scanpy'``
            under ``'scanpy_default'``, else ``'seurat'``.
        features : default None
            Seurat only: restrict testing to these source feature IDs (default all).
        groups : default None
            Scanpy only: groups to test (default all observed labels); unknown labels are rejected.
        logfc_threshold : default 0.1
            Minimum ``avg_log2_fc``; Seurat: pre-test filter (signed when ``only_pos``), Scanpy:
            post-ranking filter.
        min_pct : default None
            Minimum detection rate; Seurat: pre-test on max of ``pct_1``/``pct_2`` (default 0.01);
            Scanpy: post-ranking on ``pct_1`` (default 0.1).
        min_diff_pct : default None
            Seurat only: minimum ``pct_1 - pct_2`` difference before the test (default ``-inf``).
        only_pos : default None
            Seurat only: keep only positive fold changes (default ``False``).
        max_cells_per_ident : default None
            Downsample before the test (Seurat: each side to at most this many cells, R
            ``set.seed``/``sample`` port; Scanpy: each observed group to at most this many cells,
            NumPy ``default_rng``).
        random_seed : default None
            Seed for downsampling (default 1 for Seurat, 42 for Scanpy).
        min_cells_group : default 3
            Minimum cells in a group and in its rest; Seurat skips the group with a warning, Scanpy
            raises ``ValueError``.
        return_thresh : default None
            Seurat only: drop rows with ``p_value >= return_thresh`` (default 0.01).
        pseudocount : default None
            Seurat only: pseudocount in the fold-change calculation (default 1.0).
        base : default None
            Seurat only: logarithm base of the fold change (default 2.0); other bases rename the
            column ``avg_log_fc``/``avg_log{base}_fc``.
        test : default None
            Seurat only: ``'wilcox'`` (presto Wilcoxon, default), ``'t'`` (Welch t test) or
            ``'LR'`` (logistic-regression likelihood-ratio test).
        adjusted_p_value_cutoff : default None
            Scanpy only: keep rows with ``adjusted_p_value`` below this (default 0.05).
        final_min_log2_fc : default None
            Scanpy only: keep rows with ``avg_log2_fc`` above this (default 0.25).
        final_min_pct_in_group : default None
            Scanpy only: keep rows with ``pct_1`` above this (default 0.1).
        final_min_pct_difference : default None
            Scanpy only: keep rows with ``pct_1 - pct_2`` above this (default 0.1).
        exclude_qc_genes : default None
            Scanpy only: drop mitochondrial, ribosomal, heat-shock and MALAT1 names (default
            ``True``).
        exclude_ensembl : default None
            Scanpy only: drop Ensembl-ID features (default ``False``).
        top_n : default None
            Scanpy only: keep the first ``top_n`` rows per cluster.
        sample_column : default None
            Optional ``obs`` column; appends ``n_samples_group``/``n_samples_out_group`` (samples
            with at least one cell); never changes the test.
        gene_symbol_column : default None
            Optional ``var`` column appended as ``gene_symbol`` (Scanpy QC-name exclusion matches
            on it).

        Returns
        -------
        ``pandas.DataFrame`` with ``p_value, avg_log2_fc, pct_1, pct_2, adjusted_p_value, cluster,
        gene_id`` (``adjusted_p_value`` is Bonferroni for Seurat, BH for Scanpy); the Scanpy method
        adds ``score, pct_difference, marker_score, n_cells_group, n_cells_out_group``; optional
        sample-support and ``gene_symbol`` columns; ``attrs['route']`` records the method.

        Examples
        --------
        >>> markers = obj.find_all_markers(source='layer:lognorm', groupby='celltype', route='seurat', only_pos=True)
        """
        from sctidy.annotation.markers import find_all_markers
        return find_all_markers(self, source=source, groupby=groupby, route=route,
            features=features, groups=groups, logfc_threshold=logfc_threshold, min_pct=min_pct,
            min_diff_pct=min_diff_pct, only_pos=only_pos, max_cells_per_ident=max_cells_per_ident,
            random_seed=random_seed, min_cells_group=min_cells_group, return_thresh=return_thresh,
            pseudocount=pseudocount, base=base, test=test, adjusted_p_value_cutoff=adjusted_p_value_cutoff,
            final_min_log2_fc=final_min_log2_fc, final_min_pct_in_group=final_min_pct_in_group,
            final_min_pct_difference=final_min_pct_difference, exclude_qc_genes=exclude_qc_genes,
            exclude_ensembl=exclude_ensembl, top_n=top_n, sample_column=sample_column,
            gene_symbol_column=gene_symbol_column)

    @single_threaded
    def find_all_cluster_markers(self, *, source=None, groupby=None, logfc_threshold=0.1, min_pct=0.1,
                                 max_cells_per_ident=2000, random_seed=42,
                                 adjusted_p_value_cutoff=0.05, final_min_log2_fc=0.25,
                                 final_min_pct_in_group=0.1, final_min_pct_difference=0.1,
                                 exclude_qc_genes=True, exclude_ensembl=True,
                                 qc_gene_pattern=r'^(?:MT-|RPL|RPS|HSP(?!G))|^MALAT1$',
                                 top_n=50, plot_top_n=10,
                                 compute_score_markers=False, score_source=None, top_score_n=None,
                                 compute_sample_consistency=False, sample_column=None,
                                 min_cells_per_sample_group=3, min_positive_sample_fraction=None,
                                 scaled_source=None, facet_column=None):
        """find_all_cluster_markers.R in one call: filtered markers, top/plot markers, optional scoreMarkers and sample consistency, DotPlot/DoHeatmap data.

        Parameters
        ----------
        source : default None
            ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p normalized values on the
            main feature axis (Seurat ``data`` layer). ``None`` picks the one source registered as
            natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
            ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer
            reproduces LogNormalize); among several the object default (``set_default_source``)
            chooses, otherwise it raises, as it does when there is none. A source registered as raw
            counts (``X`` and ``layers['counts']`` as loaded) raises.
        groupby : default None
            ``obs`` column with the groups (R ``group_column``). ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        logfc_threshold : default 0.1
            ``FindAllMarkers`` pre-test log2 fold-change filter (R
            ``marker_test_logfc_threshold``).
        min_pct : default 0.1
            ``FindAllMarkers`` pre-test detection filter (R ``marker_test_min_pct``).
        max_cells_per_ident : default 2000
            Cells sampled per group before the test (R ``max_cells_per_group``); ``None`` uses all.
        random_seed : default 42
            Seed of the downsampling (R ``set.seed`` stream).
        adjusted_p_value_cutoff : default 0.05
            Keep markers with ``adjusted_p_value`` strictly below this (R
            ``max_adjusted_p_value``).
        final_min_log2_fc : default 0.25
            Keep markers with ``avg_log2_fc`` strictly above this.
        final_min_pct_in_group : default 0.1
            Keep markers with ``pct_1`` strictly above this.
        final_min_pct_difference : default 0.1
            Keep markers with ``pct_1 - pct_2`` strictly above this.
        exclude_qc_genes : default True
            Drop genes matching ``qc_gene_pattern`` from both marker tables.
        exclude_ensembl : default True
            Drop bare Ensembl gene IDs (``ENSG...``, ``ENSMUSG...``) from both marker tables.
        qc_gene_pattern : default r'^(?:MT-|RPL|RPS|HSP(?!G))|^MALAT1$'
            Regular expression of QC genes, R's default (human; for mouse use
            ``^(?:mt-|Rpl|Rps|Hsp(?!g))|^Malat1$``).
        top_n : default 50
            Markers kept per group in ``top_markers`` (R ``top_markers_per_group``).
        plot_top_n : default 10
            Markers per group selected for the plot genes (R ``plot_top_markers_per_group``).
        compute_score_markers : default False
            Add scran ``scoreMarkers`` rankings.
        score_source : default None
            Source for ``scoreMarkers``; ``None`` uses ``source``.
        top_score_n : default None
            Rows per group in ``top_score_markers``; ``None`` uses ``top_n``.
        compute_sample_consistency : default False
            Add within-sample detection-direction consistency; needs ``sample_column``.
        sample_column : default None
            ``obs`` column with sample or donor IDs (consistency only).
        min_cells_per_sample_group : default 3
            Minimum target and background cells within a sample for it to count.
        min_positive_sample_fraction : default None
            Minimum ``direction_consistency`` for ``robust_markers``; ``None`` leaves it ``None``.
        scaled_source : default None
            Optional scaled source (Seurat ``scale.data``, e.g. ``'layer:scaled'``) used for the
            heatmap when it holds every plot gene.
        facet_column : default None
            Optional categorical ``obs`` column; plot data are summarised within its strata (marker
            testing stays pooled).

        Returns
        -------
        ``dict`` with R's eleven elements: ``all_markers`` (filtered markers with ``marker_score``,
        per cluster by decreasing score), ``top_markers``, ``plot_markers``, ``dot_plot``
        (``prepare_dotplot`` data with ``.plot_dotplot()``), ``heatmap`` (dict ``matrix`` genes x
        cells, ``cell_group``, optional ``plot_facet``), ``score_markers`` and
        ``top_score_markers`` (``None`` unless computed), ``score_markers_status``
        (``'not_run'``/``'completed'``), ``sample_consistency`` (per cluster and gene
        ``eligible_samples``, ``positive_samples``, ``negative_samples``, ``neutral_samples``,
        ``direction_consistency``, ``sample_coverage``), ``sample_consistency_status``
        (``'not_run'``, ``'single_sample_not_applicable'``, ``'completed'`` or
        ``'no_eligible_sample_group_pairs'``) and ``robust_markers``.

        Examples
        --------
        >>> result = obj.find_all_cluster_markers(source='layer:lognorm', groupby='celltype', top_n=20)
        """
        from sctidy.annotation.markers import find_all_cluster_markers
        return find_all_cluster_markers(self, source=source, groupby=groupby,
            logfc_threshold=logfc_threshold, min_pct=min_pct,
            max_cells_per_ident=max_cells_per_ident, random_seed=random_seed,
            adjusted_p_value_cutoff=adjusted_p_value_cutoff, final_min_log2_fc=final_min_log2_fc,
            final_min_pct_in_group=final_min_pct_in_group,
            final_min_pct_difference=final_min_pct_difference, exclude_qc_genes=exclude_qc_genes,
            exclude_ensembl=exclude_ensembl, qc_gene_pattern=qc_gene_pattern, top_n=top_n,
            plot_top_n=plot_top_n, compute_score_markers=compute_score_markers,
            score_source=score_source, top_score_n=top_score_n,
            compute_sample_consistency=compute_sample_consistency, sample_column=sample_column,
            min_cells_per_sample_group=min_cells_per_sample_group,
            min_positive_sample_fraction=min_positive_sample_fraction, scaled_source=scaled_source,
            facet_column=facet_column)

    @single_threaded
    def run_nichenet(self, *, source=None, groupby=None, receiver, condition_column, condition_oi,
                    condition_reference, sender='all', species=None, prior=None,
                    cache_dir=None, expression_pct=0.10, log2_fc_cutoff=0.25, regulation='DE',
                    filter_top_ligands=True, top_n_ligands=30, top_n_targets=200,
                    cutoff_visualization=0.33):
        """Port of nichenetr ``nichenet_seuratobj_aggregate``: expressed genes per cell type, receiver
        condition DE (Seurat ``FindMarkers`` port, wilcox, ``logfc.threshold = 0.1``, Bonferroni;
        genes with ``adjusted_p_value <= 0.05`` and the fold-change rule form the gene set),
        potential ligands with expressed receptors, ligand activities ranked by ``aupr_corrected``,
        ligand-target and ligand-receptor links, and sender DE log fold changes of the potential
        ligands. No plots are produced.

        Method form of ``sctidy.communication.nichenet.run_nichenet`` applied to this object.

        Parameters
        ----------
        source : default None
            Expression source registered as ``kind='log1p_normalized'``. ``None`` picks the one
            source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
            (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object
            whose ``data`` layer reproduces LogNormalize); among several the object default
            (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        groupby : default None
            ``obs`` column with cell types. ``None`` uses the active identity
            (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
            ``run_samples_clustering``) and raises when none is recorded.
        receiver : required
            Receiver cell type label(s) present in ``groupby``.
        condition_column : required
            ``obs`` column with condition labels.
        condition_oi : required
            Condition label(s) of interest.
        condition_reference : required
            Reference condition label(s).
        sender : default 'all'
            ``'all'`` (every cell type), ``'undefined'`` (all genes and prior genes treated as
            sender-expressed; no sender DE) or sender cell type label(s).
        species : default None
            ``'human'`` or ``'mouse'``; selects the prior. ``None`` uses the species recorded on
            the object (or its Ensembl gene IDs) and raises when it is unknown.
        prior : default None
            Dict from ``load_nichenet_prior``; ``None`` loads it from ``cache_dir``. Its manifest
            species must match.
        cache_dir : default None
            Prior cache directory used when ``prior`` is ``None``.
        expression_pct : default 0.1
            Detection fraction in ``[0, 1]`` for expressed genes; also the receiver DE ``min.pct``.
        log2_fc_cutoff : default 0.25
            Finite log2 fold-change cutoff for the receiver gene set.
        regulation : default 'DE'
            Gene-set rule: ``'DE'`` (
        filter_top_ligands : default True
            Strict bool; ``True`` follows up only the top ``top_n_ligands`` (ties kept), ``False``
            all ligands.
        top_n_ligands : default 30
            Positive integer number of top ligands.
        top_n_targets : default 200
            Positive integer ``n`` passed to ``get_weighted_ligand_target_links``.
        cutoff_visualization : default 0.33
            Quantile in ``[0, 1]`` passed as ``cutoff`` to ``prepare_ligand_target_visualization``.

        Returns
        -------
        ``sctidy_plot_dict`` with keys ``ligand_activities``, ``top_ligands``, ``top_targets``,
        ``top_receptors``, ``ligand_target_matrix``, ``ligand_target_df``,
        ``ligand_activity_matrix``, ``ligand_receptor_matrix``, ``ligand_receptor_df``,
        ``ligand_lfc_matrix``, ``sender_de``, ``receiver_de``, ``geneset_oi``,
        ``background_expressed_genes``, ``expressed_ligands``, ``expressed_receptors``,
        ``potential_ligands``, ``parameters``, ``provenance``.

        Examples
        --------
        >>> nichenet = obj.run_nichenet(source='layer:lognorm', groupby='celltype', receiver='T cell', condition_column='condition', condition_oi='stim', condition_reference='ctrl', species='human', cache_dir='nichenet_cache')
        """
        from sctidy.core.plot_data import _make_plot_data as make_plot_data
        from sctidy.communication.nichenet import run_nichenet
        return make_plot_data(run_nichenet(self, source=source, groupby=groupby, receiver=receiver,
            condition_column=condition_column, condition_oi=condition_oi,
            condition_reference=condition_reference, sender=sender, species=species, prior=prior,
            cache_dir=cache_dir, expression_pct=expression_pct, log2_fc_cutoff=log2_fc_cutoff,
            regulation=regulation, filter_top_ligands=filter_top_ligands, top_n_ligands=top_n_ligands,
            top_n_targets=top_n_targets, cutoff_visualization=cutoff_visualization), 'run_nichenet')


# AnnData attributes forwarded by sctidy_object (explicit list; no catch-all
# __getattr__, so typos still raise and AnnData methods are not exposed implicitly).
_ANNDATA_SETTABLE = ('X', 'obs', 'var', 'layers', 'obsm', 'varm', 'obsp', 'varp', 'uns', 'raw',
                     'obs_names', 'var_names')
_ANNDATA_READ_ONLY = ('n_obs', 'n_vars', 'shape', 'is_view')


def _temporary_refs():
    """Reference count, at the start of ``sctidy_object.__init__``, of an argument nobody else holds.

    ``sctidy_object(sc.read_h5ad(path))`` passes a temporary the caller cannot write through
    later; ``sctidy_object(adata)`` passes one the caller still holds (a higher count). A
    probe class with the same signature calibrates the count for this interpreter; if a held
    argument cannot be told apart, every argument counts as held (copies instead of shares).
    """
    class _Probe:
        def __init__(self, adata, *, copy=False, validate='basic'):
            self.count = sys.getrefcount(adata)
    temporary = _Probe(object()).count
    held = object()
    return temporary if _Probe(held).count > temporary else -1


_TEMPORARY_REFS = _temporary_refs()


def _metadata_copy(adata):
    """New object for a step that writes only metadata and uns: the matrices of ``adata`` are
    shared read-only (``single_cell._shared_copy``), and obs and var object cells are detached
    as with ``sctidy_object(adata, copy=True)``."""
    result = _shared_copy(adata)
    result.obs = _copy_metadata(result.obs); result.var = _copy_metadata(result.var)
    return sctidy_object(result)


def _external_caller():
    """True when the code accessing the property (two frames up) is outside the sctidy package."""
    name = sys._getframe(2).f_globals.get('__name__', '')
    return not (name == 'sctidy' or name.startswith('sctidy.'))


# Forwarded matrix containers: user access makes them writable (sctidy.core._native.expose).
_ANNDATA_MATRICES = frozenset({'X', 'layers', 'obsm', 'varm', 'obsp', 'varp', 'raw'})


def _forwarded(name, settable):
    release = name in _ANNDATA_MATRICES

    def exposed(self, replaced=False):
        if name == 'uns':       # uns may hold large arrays shared with other objects
            _native.expose_uns(self._adata, unshare=not replaced)
        else:
            _native.expose(self._adata, release)

    def get(self):
        if settable and _external_caller():
            exposed(self)
        return getattr(self._adata, name)

    def put(self, value):
        if _external_caller():
            exposed(self, replaced=True)
        setattr(self._adata, name, value)

    return property(get, put if settable else None,
                    doc=f'``adata.{name}`` of the wrapped AnnData' + ('' if settable else ' (read only)') + '.')


for _name in _ANNDATA_SETTABLE + _ANNDATA_READ_ONLY:
    if _name in vars(sctidy_object):
        raise RuntimeError(f'sctidy_object already defines {_name!r}')
    setattr(sctidy_object, _name, _forwarded(_name, _name in _ANNDATA_SETTABLE))
del _name

# ``obj.pipe(verbs.filter, 'x > @cut')`` and ``samples.map(...)`` resolve ``@name`` in the caller's
# scope: their frames are skipped like the DataFrame verb methods.
from sctidy.core._boundary import PASSTHROUGH_CODES as _PASSTHROUGH_CODES
from sctidy.core.tidy_dict import sctidy_dict as _sctidy_dict
_PASSTHROUGH_CODES.update((sctidy_object.pipe.__code__, _sctidy_dict.map.__code__))
