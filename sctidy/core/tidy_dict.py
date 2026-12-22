"""``sctidy_dict``: the dict type returned by scTidy functions with several results.

A plain ``dict`` subclass, so every dict operation, ``json``/``pickle`` and
``isinstance(x, dict)`` keep working. It adds :meth:`sctidy_dict.pick_sub_dict`,
:meth:`sctidy_dict.drop_sub_dict`, ``keys().list()`` and, for a
``{sample_id: path}`` dict, :meth:`sctidy_dict.load_samples`, and for a ``{sample_id: object}``
dict, :meth:`sctidy_dict.write_h5ad` and
:meth:`sctidy_dict.remove_doublets_scdblfinder`, :meth:`sctidy_dict.remove_ambient_rna`,
:meth:`sctidy_dict.run_seurat_umap`, :meth:`sctidy_dict.rerun_umap` and
:meth:`sctidy_dict.tidy_records`.
This module imports nothing heavy (no pandas, AnnData or SciPy).
"""


__all__ = ['sctidy_dict']

_MISSING = ('error', 'ignore')


def _selection_keys(keys, missing):
    if missing not in _MISSING:
        raise ValueError(f"missing must be 'error' or 'ignore', not {missing!r}")
    if isinstance(keys, (str, bytes)):
        keys = [keys]
    elif isinstance(keys, (dict, set, frozenset)) or not hasattr(keys, '__iter__'):
        raise TypeError('keys must be one key (str) or a list/tuple of keys')
    return list(keys)


def _keys_view_class():
    from collections.abc import KeysView

    class sctidy_dict_keys(KeysView):
        """``sctidy_dict.keys()``: a live keys view with ``.list()``."""
        __slots__ = ()

        def list(self):
            """The keys as a ``list``, in insertion order."""
            return list(dict.keys(self._mapping))

        def __iter__(self):
            return iter(dict.keys(self._mapping))

        def __reversed__(self):
            return reversed(dict.keys(self._mapping))

        def __contains__(self, key):
            return key in dict.keys(self._mapping)

        @property
        def mapping(self):
            """Read-only proxy of the dict, as ``dict_keys.mapping``."""
            from types import MappingProxyType
            return MappingProxyType(self._mapping)

        def __repr__(self):
            return f'{type(self).__name__}({self.list()!r})'

    sctidy_dict_keys.__module__ = __name__
    return sctidy_dict_keys


_KEYS_VIEW = None


def _keys_view(mapping):
    global _KEYS_VIEW
    if _KEYS_VIEW is None:
        _KEYS_VIEW = _keys_view_class()
    return _KEYS_VIEW(mapping)


class sctidy_dict(dict):
    """Dict of named results (``dict`` subclass) with ``pick_sub_dict`` and ``drop_sub_dict``.

    scTidy functions that return several results return a ``sctidy_dict``; AnnData values inside it
    are ``sctidy_object`` and nested dicts are ``sctidy_dict`` too. It is otherwise a normal dict;
    ``results.type`` is the class name ``'sctidy_dict'`` (read only).

    Examples
    --------
    >>> from sctidy.core.tidy_dict import sctidy_dict
    >>> results = sctidy_dict(plots=plots, thresholds=thresholds)
    """

    __slots__ = ()

    def keys(self):
        """Keys view, as ``dict.keys()``, with ``.list()`` giving the keys as a ``list``.

        Returns
        -------
        Keys view (``len``, iteration, ``in``, set operations, ``reversed`` and ``.mapping`` as
        ``dict_keys``) that follows later changes of the dict; ``.list()`` returns the keys in
        insertion order.

        Examples
        --------
        >>> samples.keys().list()
        """
        return _keys_view(self)

    @property
    def type(self):
        """Class name, ``'sctidy_dict'`` (read only)."""
        return type(self).__name__

    @property
    def names(self):
        """Keys as a ``list``, in insertion order (R ``names(obj.list)``; read only)."""
        return list(dict.keys(self))

    def pick_sub_dict(self, keys, *, missing='error'):
        """Sub-dictionary with the given keys, in the order given.

        Parameters
        ----------
        keys : required
            One key (a string) or a list/tuple of keys.
        missing : default 'error'
            ``'error'`` raises ``KeyError`` listing every key that is not present; ``'ignore'``
            skips missing keys.

        Returns
        -------
        ``sctidy_dict`` — The selected entries; values are the same objects (not copies).

        Examples
        --------
        >>> from sctidy.core.tidy_dict import sctidy_dict
        >>> plots = sctidy_dict(scatter=1, violin=2, density=3).pick_sub_dict(['violin', 'scatter'])
        """
        keys = _selection_keys(keys, missing)
        absent = [k for k in keys if k not in self]
        if absent and missing == 'error':
            raise KeyError(f'keys not present: {absent!r}; available: {list(self)!r}')
        return sctidy_dict((k, self[k]) for k in dict.fromkeys(keys) if k in self)

    def drop_sub_dict(self, keys, *, missing='error'):
        """Exclude the given keys without changing the original dictionary.

        Parameters
        ----------
        keys : required
            One string or bytes key or a list/tuple of keys. Repeated keys count once.
        missing : default 'error'
            ``'error'`` lists all missing and available keys in a ``KeyError``. ``'ignore'`` skips
            missing keys.

        Returns
        -------
        ``sctidy_dict`` — A new dictionary in original insertion order with the same value objects.

        Examples
        --------
        >>> from sctidy.core.tidy_dict import sctidy_dict
        >>> plots = sctidy_dict(scatter=1, violin=2, density=3)
        >>> selected = plots.pick_sub_dict('violin')
        >>> remaining = plots.drop_sub_dict('violin')
        """
        excluded = dict.fromkeys(_selection_keys(keys, missing))
        if missing == 'error':
            absent = [k for k in excluded if k not in self]
            if absent:
                raise KeyError(f'keys not present: {absent!r}; available: {list(self)!r}')
        return sctidy_dict((k, v) for k, v in self.items() if k not in excluded)

    def map(self, function, /, *args, **kwargs):
        """``function(value, *args, **kwargs)`` for every value, in order: a new ``sctidy_dict`` with
        the same keys and the results (AnnData results become ``sctidy_object``, dict results
        ``sctidy_dict``). Use it to run any per-sample step on a ``{sample_id: object}`` dict and
        keep chaining, e.g. ``samples.map(calculate_qc,
        source='layer:counts').run_qc_report(...)``. The dict itself is never changed; whether a
        sample object is modified is decided by ``function`` (its own ``inplace``). Nothing is
        recorded by ``map`` itself: a scTidy function records one history step per sample.

        Parameters
        ----------
        function : required
            Callable taking one value as its first argument.
        *args
            Further positional arguments for ``function``.
        **kwargs
            Keyword arguments for ``function``, the same for every value.

        Returns
        -------
        ``sctidy_dict`` with the same keys in the same order and one result per value.

        Examples
        --------
        >>> from sctidy.qc.metrics import calculate_qc
        >>> samples = samples.map(calculate_qc, source='layer:counts')
        """
        if not callable(function):
            raise TypeError(f'map needs a callable, not {type(function).__name__}')
        from sctidy.core._boundary import to_sctidy
        return to_sctidy({key: function(value, *args, **kwargs) for key, value in self.items()})

    def tidy_records(self, path=None, *, keys=None):
        """One step record of every sample as a table; see sctidy.core.records.tidy_records.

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
        ``pandas.DataFrame`` as from ``tidy_records``, with a ``sample_id`` column.

        Examples
        --------
        >>> rho = samples.tidy_records('ambient_rna', keys=['rho', 'rho_low', 'rho_high'])
        """
        from sctidy.core.records import tidy_records
        return tidy_records(self, path, keys=keys)

    def write_h5ad(self, directory, *, overwrite=False, **kwargs):
        """Writes a ``{key: object}`` dict to a directory: one ``.h5ad`` per key plus a manifest.

        Parameters
        ----------
        directory : required
            Output directory; created if absent (its parent must exist).
        overwrite : default False
            Python bool. ``False`` raises ``FileExistsError`` when the manifest or any target file
            already exists. ``True`` writes a new batch under unique names, then switches the
            manifest and retires replaced sample files. Use ``read_h5ad_dict`` to read the batch.
        **kwargs
            Passed to ``AnnData.write_h5ad`` for every file (e.g. ``compression='gzip'``).

        Returns
        -------
        ``None``.

        Examples
        --------
        >>> samples.write_h5ad('samples_h5ad')
        """
        from sctidy.core._h5ad_io import write_dict
        write_dict(self, directory, overwrite=overwrite, **kwargs)

    def load_samples(self, *, platform, matrix='filtered', species=None, min_cells=None,
                     min_features=None, gene_expression_name='Gene Expression',
                     sample_column='sample_id', add_qc_metrics=True, reader_options=None,
                     return_type='object', split_by=None, gene_symbol_column=None):
        """load_samples on this ``{sample_id: path}`` dict, e.g. the result of ``find_sample_paths``.

        Parameters
        ----------
        platform : required
            Required: ``'10x_chromium'``, ``'visium'``, ``'visium_hd'`` or ``'stereoseq'``; never
            inferred from the files (give the same platform as to ``find_sample_paths``).
        matrix : default 'filtered'
            ``'10x_chromium'`` only: ``'filtered'`` (called cells) or ``'raw'`` (all droplets,
            every gene kept). ``'raw'`` on a matrix named as filtered raises ``ValueError``, and so
            does cell or gene filtering of a matrix named as raw. Spatial platforms accept only
            ``'filtered'``; select another matrix with ``reader_options={'matrix_file': ...}``.
        species : default None
            ``'human'`` or ``'mouse'``, recorded on every sample (``uns['sctidy']['species']``, see
            ``set_species``) and used by later functions, e.g. for the gene patterns of
            ``add_qc_metrics``. ``None`` takes it from the Ensembl gene IDs (``var['gene_ids']`` of
            10x/Space Ranger output: ``ENSG`` human, ``ENSMUSG`` mouse) or from a species already
            recorded on AnnData input, and raises when neither gives it.
        min_cells : default None
            ``'10x_chromium'`` only. Non-negative number; genes detected in fewer cells are removed
            (``min.cells``). ``None`` uses 3 for ``matrix='filtered'`` and 0 for ``'raw'``, which
            only accepts 0.
        min_features : default None
            ``'10x_chromium'`` only. Non-negative number; cells with fewer detected genes are
            removed (``min.features``). ``None`` uses 200 for ``matrix='filtered'`` and 0 for
            ``'raw'``, which only accepts 0.
        gene_expression_name : default 'Gene Expression'
            ``'10x_chromium'``: RNA feature type to keep. Required whenever types are declared.
        sample_column : default 'sample_id'
            Obs column receiving the sample ID (spatial objects always also have ``sample_id``).
        add_qc_metrics : default True
            Python bool. ``True`` adds ``pct_mt``, ``pct_hb`` and ``pct_rb`` with
            ``add_qc_metrics``.
        reader_options : default None
            Spatial platforms only: dict of keyword arguments for the reader shared by all samples
            (``read_visium``/``read_visium_hd``: e.g. ``bin_size``, ``tissue_only``,
            ``matrix_file``, ``load_images``; ``read_stereoseq``: ``bin_size`` (required),
            ``lattice_pitch``, ...). ``tissue_only`` defaults to ``True`` here (R ``filter.matrix =
            TRUE``); ``sample_id`` cannot be set.
        return_type : default 'object'
            ``'object'`` wraps each sample in a ``sctidy_object``; ``'anndata'`` returns the
            ``AnnData`` objects themselves.
        split_by : default None
            AnnData input of ``load_samples`` only; must be ``None`` for this dict of paths.
        gene_symbol_column : default None
            AnnData input of ``load_samples`` only; must be ``None`` for this dict of paths.

        Returns
        -------
        ``sctidy_dict`` mapping sample ID -> ``sctidy_object`` (default) or ``AnnData``, in the
        order of this dict.

        Examples
        --------
        >>> samples = st.find_sample_paths('data', platform='10x_chromium').load_samples(platform='10x_chromium')
        """
        from sctidy.io.object_io import load_samples
        return load_samples(
            self, platform=platform, matrix=matrix, species=species, min_cells=min_cells,
            min_features=min_features, gene_expression_name=gene_expression_name,
            sample_column=sample_column, add_qc_metrics=add_qc_metrics,
            reader_options=reader_options, return_type=return_type, split_by=split_by,
            gene_symbol_column=gene_symbol_column)

    def remove_doublets_scdblfinder(self, *, source=None, library_column,
                                    unassessed='keep', expected_doublet_rate=None,
                                    doublet_rate_sd=None, cluster_column=None, n_features=1352, n_components=20,
                                    n_artificial=None, n_iter=3, min_cells=30, random_seed=42,
                                    overwrite=False):
        """remove_doublets_scdblfinder on this ``{sample_id: object}`` dict.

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
        ``sctidy_dict`` ``{sample_id: sctidy_object}`` in the same order.

        Examples
        --------
        >>> cleaned = samples.remove_doublets_scdblfinder(library_column='sample_id', expected_doublet_rate=0.06)
        """
        from sctidy.core._boundary import to_sctidy
        from sctidy.qc.doublets import remove_doublets_scdblfinder
        return to_sctidy(remove_doublets_scdblfinder(
            self, source=source, library_column=library_column, unassessed=unassessed,
            expected_doublet_rate=expected_doublet_rate, doublet_rate_sd=doublet_rate_sd,
            cluster_column=cluster_column,
            n_features=n_features, n_components=n_components, n_artificial=n_artificial,
            n_iter=n_iter, min_cells=min_cells, random_seed=random_seed, overwrite=overwrite))

    def remove_ambient_rna(self, raw=None, *, method='soupx', source='layer:counts',
                           counts_source=False, cluster_column=None, contamination=None,
                           cluster_resolution=0.5, cluster_dims=30, n_top_genes=2000,
                           round_to_int=True, random_seed=42, soup_range=(0, 100),
                           recompute_qc=True, species=None, estimate_arguments=None,
                           decontx_arguments=None, overwrite=False):
        """remove_ambient_rna on this ``{sample_id: object}`` dict.

        Parameters
        ----------
        raw : default None
            Raw (unfiltered) droplets of each sample, usually the ``sctidy_dict`` of
            ``find_sample_paths(..., matrix='raw').load_samples(platform='10x_chromium',
            matrix='raw')`` with the same sample IDs as this dict. Also accepted: a mapping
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
        ``sctidy_dict`` ``{sample_id: sctidy_object}`` in the same order.

        Examples
        --------
        >>> raw = st.find_sample_paths('data', platform='10x_chromium', matrix='raw').load_samples(platform='10x_chromium', matrix='raw')
        >>> corrected = filtered.remove_ambient_rna(raw)
        >>> decontaminated = filtered.remove_ambient_rna(method='decontx')
        """
        from sctidy.core._boundary import to_sctidy
        from sctidy.workflows.ambient_workflow import remove_ambient_rna
        return to_sctidy(remove_ambient_rna(
            self, raw, method=method, source=source, counts_source=counts_source,
            cluster_column=cluster_column,
            contamination=contamination, cluster_resolution=cluster_resolution,
            cluster_dims=cluster_dims, n_top_genes=n_top_genes,
            round_to_int=round_to_int, random_seed=random_seed, soup_range=soup_range,
            recompute_qc=recompute_qc, species=species, estimate_arguments=estimate_arguments,
            decontx_arguments=decontx_arguments, overwrite=overwrite))

    def run_qc_report(self, *, sample_name='sample', qc_columns=None, batch_column='sample_id',
                      n_mads=4, directions=None, log_columns=None, scatter_x=None,
                      scatter_y=None, facet_column=None, fixed_thresholds=None,
                      overwrite=False, min_diff='auto'):
        """run_qc_report on this ``{sample_id: object}`` dict.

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
        ``sctidy_dict`` as from ``run_qc_report``; ``obj_filtered`` holds the filtered samples.

        Examples
        --------
        >>> filtered = samples.remove_doublets_scdblfinder(library_column='sample_id').run_qc_report()['obj_filtered']
        """
        from sctidy.core._boundary import to_sctidy
        from sctidy.qc.filtering import run_qc_report
        return to_sctidy(run_qc_report(
            self, sample_name=sample_name, qc_columns=qc_columns, batch_column=batch_column,
            n_mads=n_mads, directions=directions, log_columns=log_columns, scatter_x=scatter_x,
            scatter_y=scatter_y, facet_column=facet_column, fixed_thresholds=fixed_thresholds,
            overwrite=overwrite, min_diff=min_diff))

    def set_workflow(self, workflow, *, inplace=False):
        """set_workflow on every sample of this ``{sample_id: object}`` dict.

        Parameters
        ----------
        workflow : required
            ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.
        inplace : default False
            Bool; write into the samples of this dict and return it.

        Returns
        -------
        ``sctidy_dict`` of the samples with the workflow recorded (this dict when
        ``inplace=True``).

        Examples
        --------
        >>> samples = samples.set_workflow('seurat_default')
        """
        from sctidy.core._boundary import to_sctidy
        from sctidy.workflows.samples_workflow import set_workflow
        result = set_workflow(self, workflow, inplace=inplace)
        return result if inplace else to_sctidy(result)

    def get_workflow(self):
        """Workflow shared by the samples of this dict (``'sctidy'`` when none is set).

        Returns
        -------
        ``str``: ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.

        Examples
        --------
        >>> samples.get_workflow()
        """
        from sctidy.workflows.samples_workflow import get_workflow
        return get_workflow(self)

    def set_species(self, species, *, inplace=False):
        """set_species on every sample of this ``{sample_id: object}`` dict.

        Parameters
        ----------
        species : required
            ``'human'`` or ``'mouse'``; Ensembl gene IDs of the other species raise.
        inplace : default False
            Bool; write into the samples of this dict and return it.

        Returns
        -------
        ``sctidy_dict`` of the samples with the species recorded (this dict when ``inplace=True``).

        Examples
        --------
        >>> samples = samples.set_species('mouse')
        """
        from sctidy.core._boundary import to_sctidy
        from sctidy.workflows.samples_workflow import set_species
        result = set_species(self, species, inplace=inplace)
        return result if inplace else to_sctidy(result)

    def get_species(self):
        """Species shared by the samples of this dict (``None`` unless every sample records it).

        Returns
        -------
        ``'human'``, ``'mouse'`` or ``None``.

        Examples
        --------
        >>> samples.get_species()
        """
        from sctidy.workflows.samples_workflow import get_species
        return get_species(self)

    def run_seurat_umap(self, *, reduction='pca', dims=None, n_neighbors=30, n_components=2,
                        metric='cosine', n_epochs=None, learning_rate=1.0, min_dist=0.3, spread=1.0,
                        set_op_mix_ratio=1.0, local_connectivity=1, repulsion_strength=1.0,
                        negative_sample_rate=5, a=None, b=None, random_seed=42,
                        reduction_name='umap', overwrite=False, inplace=False):
        """run_seurat_umap on every sample of this ``{sample_id: object}`` dict, each from its own
        reduction; cluster labels stay as they are.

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
            Bool; write into the samples of this dict and return it.

        Returns
        -------
        ``sctidy_dict`` ``{sample_id: sctidy_object}`` in the same order (this dict when
        ``inplace=True``).

        Examples
        --------
        >>> samples = samples.run_seurat_umap(reduction='pca', dims=30, random_seed=7)
        """
        from sctidy.pp.snn_graph import run_seurat_umap
        return self._each_sample(run_seurat_umap, inplace, dict(
            reduction=reduction, dims=dims, n_neighbors=n_neighbors, n_components=n_components,
            metric=metric, n_epochs=n_epochs, learning_rate=learning_rate, min_dist=min_dist,
            spread=spread, set_op_mix_ratio=set_op_mix_ratio,
            local_connectivity=local_connectivity, repulsion_strength=repulsion_strength,
            negative_sample_rate=negative_sample_rate, a=a, b=b, random_seed=random_seed,
            reduction_name=reduction_name, overwrite=overwrite))

    def rerun_umap(self, *, random_seed=None, umap_key='umap', key_added=None, min_dist=None,
                   spread=None, overwrite=False, inplace=False):
        """rerun_umap on every sample of this ``{sample_id: object}`` dict.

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
            Bool; write into the samples of this dict and return it.

        Returns
        -------
        ``sctidy_dict`` ``{sample_id: sctidy_object}`` in the same order (this dict when
        ``inplace=True``).

        Examples
        --------
        >>> samples = samples.rerun_umap(random_seed=7)
        """
        from sctidy.workflows.samples_workflow import rerun_umap
        return self._each_sample(rerun_umap, inplace, dict(
            random_seed=random_seed, umap_key=umap_key, key_added=key_added, min_dist=min_dist,
            spread=spread, overwrite=overwrite))

    def _each_sample(self, function, inplace, options):
        """``function`` on every AnnData/sctidy_object value; a sctidy_dict in the same order, or
        this dict when ``inplace``."""
        from sctidy.core._boundary import to_sctidy
        from sctidy.core.tidy_object import sctidy_object
        import anndata
        name = function.__name__
        if not self:
            raise ValueError(f'{name} needs at least one sample')
        wrong = [k for k, v in self.items() if not isinstance(v, (anndata.AnnData, sctidy_object))]
        if wrong:
            raise TypeError(f'{name} needs AnnData or sctidy_object values; not for {wrong}')
        if inplace:
            # Every sample is computed first (the results share the unchanged matrices
            # read-only), so a sample that fails leaves all samples unchanged; the results are
            # then moved into the samples.
            results = [function(value, **options) for value in self.values()]
            for value, result in zip(self.values(), results):
                _commit(getattr(value, '_adata', value), getattr(result, '_adata', result))
            return self
        return to_sctidy({k: function(v, **options) for k, v in self.items()})

    def run_samples_integration(self, *, source=None, route=None, batch_column='sample_id',
                                n_top_genes=2000,
                                exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None,
                                g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0,
                                random_seed=42, max_dense_bytes=20_000_000_000, overwrite=False):
        """run_samples_integration on this ``{sample_id: object}`` dict: merges the samples and runs
        the integration on the Seurat or Scanpy route.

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

        Returns
        -------
        ``sctidy_object`` of the merged samples, as from ``run_samples_integration``.

        Examples
        --------
        >>> integrated = filtered.run_samples_integration(source='layer:counts')
        """
        from sctidy.core._boundary import to_sctidy
        from sctidy.workflows.samples_workflow import run_samples_integration
        return to_sctidy(run_samples_integration(
            self, source=source, route=route, batch_column=batch_column,
            n_top_genes=n_top_genes, exclude_genes=exclude_genes,
            exclude_sex_genes=exclude_sex_genes,
            run_cell_cycle=run_cell_cycle, s_genes=s_genes, g2m_genes=g2m_genes,
            vars_to_regress=vars_to_regress, harmony_lambda=harmony_lambda,
            random_seed=random_seed, max_dense_bytes=max_dense_bytes, overwrite=overwrite))


def _commit(target, result):
    """Move a non-inplace result (same cells and features) into ``target``, keeping its identity.

    Slots the result still shares read-only with ``target`` are left as they are; new or
    replaced matrices and obs/var/uns are taken from the result, slots it dropped are removed.
    """
    import numpy as np
    from scipy import sparse
    from sctidy.core import _native

    def same(new, old):
        if new is old:
            return True
        if isinstance(new, np.ndarray) and isinstance(old, np.ndarray):
            return new.shape == old.shape and np.shares_memory(new, old)
        if sparse.issparse(new) and sparse.issparse(old):
            return new.shape == old.shape and np.shares_memory(new.data, old.data)
        return False

    if not (target.obs_names.equals(result.obs_names) and target.var_names.equals(result.var_names)):
        raise RuntimeError('internal error: a per-sample result changed the cells or features')
    if not same(result.X, target.X):
        target.X = result.X
    for slot in ('layers', 'obsm', 'varm', 'obsp', 'varp'):
        old, new = getattr(target, slot), getattr(result, slot)
        for key in [key for key in old.keys() if key not in new]:
            del old[key]
        for key, value in new.items():
            if key not in old or not same(value, old[key]):
                old[key] = value
    target.obs = result.obs
    target.var = result.var
    target.uns = result.uns
    _native.rebaseline(target)       # an exposed sample: baseline of the new data
