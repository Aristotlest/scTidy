"""Native, source-traced CellChat communication core (GPL-3 equations)."""
from collections.abc import Mapping
import numbers
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad
from sctidy.core._species import resolve_species
from sctidy.core._idents import resolve_groupby
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy.core import _registry

# CellChat 2.2.0 as installed in the legacy R 4.4.3 / Bioconductor 3.20 baseline
# (DESCRIPTION RemoteSha); the earlier compute pin was 75253cd (see licenses/cellchat/).
_CELLCHAT_COMMIT = "623f48f7bb0ddf3b317055d1581150fcc5fad4e3"
_REQUIRED = ("interaction_id", "ligand", "receptor", "pathway_name")
_OPTIONAL = ("ligand_subunits", "receptor_subunits", "agonist", "antagonist", "co_A_receptor", "co_I_receptor")

def _genes(value, field):
    if value is None or value is pd.NA: return []
    if isinstance(value, np.ndarray):
        if value.ndim != 1: raise ValueError(f"{field} must be scalar or one-dimensional")
        value = value.tolist()
    if isinstance(value, float) and np.isnan(value): return []
    if isinstance(value, str):
        if not value.strip(): return []
        out = [x.strip() for x in value.split("|") if x.strip()]
    elif isinstance(value, (list, tuple)):
        out = list(value)
    else: raise ValueError(f"{field} must be a pipe-delimited string or sequence")
    if any(not isinstance(x, str) or not x.strip() for x in out):
        raise ValueError(f"{field} contains invalid entries")
    # Complex subunits keep multiplicity: CellChat 2.2.0 computeExpr_complex takes the geometric
    # mean over every listed subunit row, so a repeated subunit (RA-ALDH1A1 = ALDH1A1, ALDH1A1)
    # is weighted by its count. Cofactor gene sets are sets and stay duplicate-free.
    if not field.endswith("_subunits") and len(set(out)) != len(out):
        raise ValueError(f"{field} contains duplicate entries")
    return out

@single_threaded
def validate_resource(resource):
    """Validates a CellChat-style ligand-receptor resource table and returns a normalized copy.
    Required columns are ``interaction_id`` (unique), ``ligand``, ``receptor`` and
    ``pathway_name``, all nonblank strings. Unknown columns raise.

    Parameters
    ----------
    resource : required
        ``pandas.DataFrame`` with unique columns. Optional columns are ``ligand_subunits``,
        ``receptor_subunits``, ``agonist``, ``antagonist``, ``co_A_receptor`` and
        ``co_I_receptor``; each holds pipe-delimited strings or sequences of actual gene IDs, and
        an empty value means none. A subunit listed twice in
        ``ligand_subunits``/``receptor_subunits`` counts twice in the complex geometric mean, as in
        CellChat; cofactor columns must not repeat genes.

    Returns
    -------
    ``pandas.DataFrame``, a normalized copy of ``resource`` in which the optional component columns
    are lists of gene IDs.

    Examples
    --------
    >>> from sctidy.communication.cellchat import validate_resource
    >>> resource = validate_resource(lr_resource)
    """
    if not isinstance(resource, pd.DataFrame) or not resource.columns.is_unique: raise TypeError("resource must be a DataFrame with unique columns")
    if any(c not in resource for c in _REQUIRED): raise ValueError(f"resource must contain {_REQUIRED}")
    if resource.empty or resource["interaction_id"].isna().any() or resource["interaction_id"].duplicated().any(): raise ValueError("interaction_id must be nonmissing and unique")
    for c in _REQUIRED:
        if resource[c].isna().any() or any(not isinstance(x, str) or not x.strip() for x in resource[c]): raise ValueError(f"resource {c} must contain nonblank strings")
    r = resource.copy(deep=True).reset_index(drop=True)
    for c in _OPTIONAL: r[c] = r[c].map(lambda x: _genes(x, c)) if c in r else [[] for _ in range(len(r))]
    unknown = set(resource.columns) - set(_REQUIRED) - set(_OPTIONAL)
    if unknown: raise ValueError(f"unsupported resource columns: {sorted(unknown)}")
    return r

def _validate_axis(values, name):
    if any(not isinstance(v, str) or not v.strip() for v in values) or not pd.Index(values).is_unique:
        raise ValueError(f"{name} must contain unique nonblank string IDs")


def _real_scalar(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real scalar (not bool)")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")


def _bytes_budget(value, name='max_memory_bytes'):
    # Byte budgets are positive integers (shared max_memory_bytes convention).
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer (bytes)")
    return int(value)


def _tri_mean(x):
    # CellChat 2.2.0 triMean: mean(stats::quantile(x, c(.25, .5, .5, .75))), R type 7,
    # which is NumPy's default "linear" method.
    return (np.quantile(x, .25, axis=0) + 2*np.quantile(x, .5, axis=0) + np.quantile(x, .75, axis=0)) / 4

def _matrix(data, source):
    a = data.adata if hasattr(data, "adata") else data
    if not isinstance(a, ad.AnnData) or a.isbacked: raise TypeError("data must be an in-memory AnnData or sctidy_object")
    if source == "X": x, genes = a.X, a.var_names
    elif source == "raw" and a.raw is not None: x, genes = a.raw.X, a.raw.var_names
    elif isinstance(source, str) and source.startswith("layer:") and source[6:] in a.layers: x, genes = a.layers[source[6:]], a.var_names
    else: raise ValueError("source must be X, raw, or an existing layer:<key>")
    _validate_axis(a.obs_names, "cell IDs")
    _validate_axis(genes, "selected source gene IDs")
    entry = _registry.section(a, _registry.SOURCES).get(source, {})
    if not isinstance(entry, Mapping) or entry.get("kind") not in ("log1p_normalized", "normalized"): raise ValueError("selected source must be registered as normalized")
    vals = x.data if sparse.issparse(x) else np.asarray(x)
    if vals.dtype.kind not in "iuf" or not np.isfinite(vals).all() or (vals < 0).any(): raise ValueError("expression must be finite nonnegative real")
    return a, x, pd.Index(genes)

def _components(row, side): return row[side + "_subunits"] or [row[side]]
def _group_average(x, labels, groups, method):
    out = np.zeros((len(groups), x.shape[1]), float)
    for i, g in enumerate(groups):
        z = x[np.asarray(labels) == g]
        if method == "triMean": out[i] = _tri_mean(z)
        elif method == "mean": out[i] = z.mean(axis=0)
        else: raise ValueError("aggregator must be 'triMean' or 'mean'")
    return out

def _score(avg, row, gene_index, Kh, n):
    def expr(side):
        vals = [avg[:, gene_index[g]] for g in _components(row, side)]
        # Both sides must own their expression vector: cofactors modify receptor in place.
        if len(vals) == 1:
            return np.array(vals[0], dtype=float, copy=True)
        with np.errstate(divide="ignore"):
            return np.exp(np.mean(np.log(np.maximum(vals, 0)), axis=0))
    ligand, receptor = expr("ligand"), expr("receptor")
    # CellChat adjusts receptor expression by cofactor products before the Hill function.
    for col, activating in (("co_A_receptor", True), ("co_I_receptor", False)):
        for g in row[col]:
            q = avg[:, gene_index[g]]
            receptor *= (1 + q) if activating else 1 / (1 + q)
    score = (ligand[:, None] * receptor[None, :]) ** n
    score /= Kh ** n + score * 0 + (ligand[:, None] * receptor[None, :]) ** n
    # Agonist/antagonist expressions are group factors; outer products affect both sides.
    for col, activating in (("agonist", True), ("antagonist", False)):
        factor = np.ones(avg.shape[0])
        for g in row[col]:
            q = avg[:, gene_index[g]]
            h = q ** n / (Kh ** n + q ** n)
            factor *= (1 + h) if activating else (1 - h)
        score *= factor[:, None] * factor[None, :]
    return score

@plot_data
@sctidy_io
@single_threaded
def infer_cellchat_communication(data, *, source=None, groupby=None, species=None, resource, n_boot=100, random_seed=1, aggregator="triMean", kh=0.5, hill_n=1, threshold=0.05, max_memory_bytes=512 * 1024 ** 2, population_size=True, min_cells_per_group=None):
    """Computes CellChat communication probabilities for every source-target group pair and resource
    interaction. Expression is scaled by the maximum of the whole selected source matrix, and group
    averages use the chosen aggregator. Interaction scores come from Hill functions with agonist,
    antagonist and co-receptor modifiers. The p-value is the fraction of label-permutation scores
    strictly greater than the observed score, and an observed score of 0 gets p = 1.

    - ``interactions``: ``interaction_id``, ``source``, ``target``, ``pathway_name``, ``prob``,
    ``p_value`` and ``significant``, where ``significant`` means ``prob > 0`` and ``p_value <
    threshold``.

    - ``pathways``: the full grid of ``source``, ``target``, ``pathway_name`` and ``prob``.

    - ``network``: ``source``, ``target``, ``count`` and ``weight``.

    - ``group_sizes``: ``group`` and ``n_cells``.

    - ``provenance``: a dict of run metadata.

    Parameters
    ----------
    data : required
        In-memory ``AnnData`` or ``sctidy_object``.
    source : default None
        Expression matrix to use: ``'X'``, ``'raw'`` or ``'layer:<key>'``. It must be registered
        with kind ``normalized`` or ``log1p_normalized``, and its values must be finite and
        nonnegative. All resource genes must be present. ``None`` picks the one source registered
        as natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
        ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces
        LogNormalize); among several the object default (``set_default_source``) chooses, otherwise
        it raises, as it does when there is none.
    groupby : default None
        ``obs`` column with the cell-group labels. Labels must be nonmissing, nonblank strings, and
        there must be at least 2 groups. ``None`` uses the active identity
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
        Nonnegative integer seed for NumPy ``default_rng``. It does not reproduce R's permutations.
    aggregator : default 'triMean'
        Group-average method: ``'triMean'`` (quartiles weighted 1:2:1) or ``'mean'``.
    kh : default 0.5
        Positive Hill constant.
    hill_n : default 1
        Positive Hill coefficient.
    threshold : default 0.05
        P-value threshold in [0, 1]. ``significant`` and the network use ``pvalue < threshold``;
        pathway aggregation uses ``pvalue <= threshold``.
    max_memory_bytes : default 512 * 1024 ** 2
        Positive integer budget in bytes for planned allocations. Exceeding it raises
        ``MemoryError``. This is a conservative check, not an RSS limit.
    population_size : default True
        Strict bool. ``True`` (the default of the reference script ``run_cellchat.R``; CellChat's
        own ``computeCommunProb(population.size=)`` default is ``FALSE``) multiplies scores by the
        source and target cell fractions; ``False`` leaves them unweighted.
    min_cells_per_group : default None
        ``None`` or a positive integer. Groups whose ``n_cells`` is less than or equal to this
        value get probability 0.

    Returns
    -------
    ``sctidy_plot_dict`` (see ``sctidy.core.plot_data``; draw with
    ``.plot_cellchat_communication_dotplot()``) with keys ``interactions`` (one row per source,
    target and interaction: ``interaction_id``, ``source``, ``target``, ``pathway_name``, ``prob``,
    ``p_value``, ``significant``), ``pathways`` (summed ``prob`` of interactions with ``p_value <=
    threshold`` per source, target and pathway, full grid with zeros), ``network`` (``count`` and
    summed ``prob`` ``weight`` of significant interactions per source-target pair, full grid),
    ``group_sizes`` (``group``, ``n_cells``) and ``provenance`` (CellChat source commit and the
    call parameters).

    Examples
    --------
    >>> from sctidy.communication.cellchat import infer_cellchat_communication
    >>> cellchat_res = infer_cellchat_communication(adata, source='layer:lognorm', groupby='celltype', species='human', resource=lr_resource, n_boot=100)
    """
    groupby = resolve_groupby(data, groupby, caller='infer_cellchat_communication')
    species = resolve_species(species, data, caller="infer_cellchat_communication")
    if type(population_size) is not bool: raise ValueError("population_size must be a boolean")
    if min_cells_per_group is not None and (not isinstance(min_cells_per_group, numbers.Integral) or isinstance(min_cells_per_group, (bool, np.bool_)) or min_cells_per_group < 1):
        raise ValueError("min_cells_per_group must be None or a positive integer")
    if not isinstance(n_boot, numbers.Integral) or isinstance(n_boot, (bool, np.bool_)) or n_boot < 1: raise ValueError("n_boot must be a positive integer")
    if not isinstance(random_seed, numbers.Integral) or isinstance(random_seed, (bool, np.bool_)) or random_seed < 0: raise ValueError("random_seed must be a nonnegative integer")
    _real_scalar(kh, "kh", positive=True)
    _real_scalar(hill_n, "hill_n", positive=True)
    _real_scalar(threshold, "threshold")
    if not 0 <= threshold <= 1: raise ValueError("threshold must be between 0 and 1")
    budget = _bytes_budget(max_memory_bytes)
    if aggregator not in ("triMean", "mean"): raise ValueError("aggregator must be 'triMean' or 'mean'")
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(data, source, LOG1P)
    r = validate_resource(resource); a, x, genes = _matrix(data, source)
    if groupby not in a.obs: raise ValueError("unknown groupby")
    labels = a.obs[groupby].to_numpy()
    if pd.isna(labels).any() or labels.dtype.kind not in "OUS" and not isinstance(a.obs[groupby].dtype, pd.CategoricalDtype): raise ValueError("group labels must be nonmissing strings")
    if any(not isinstance(v, str) or not v.strip() for v in labels): raise ValueError("group labels must be nonblank strings")
    groups = pd.Index(pd.unique(labels)); ng, nc = len(groups), len(labels)
    if ng < 2: raise ValueError("at least two groups are required")
    needed = set()
    for _, row in r.iterrows():
        for side in ("ligand", "receptor"): needed.update(_components(row, side))
        for c in ("agonist", "antagonist", "co_A_receptor", "co_I_receptor"): needed.update(row[c])
    missing = sorted(needed - set(genes))
    if missing: raise ValueError(f"resource genes missing from selected source: {missing}")
    idx = {g:i for i,g in enumerate(genes)}; cols = [idx[g] for g in sorted(needed)]
    group_sizes = np.asarray([(labels == g).sum() for g in groups], dtype=float)
    population_fraction = group_sizes / nc
    # Conservative incremental peak plan, before any sparse densification.
    # Include expression copies/quantile scratch, observed and bootstrap averages,
    # permutation list + stacked plan, both full LR tensors, and score scratch.
    nlr, npw = len(r), r.pathway_name.nunique()
    pair_count = ng * ng
    array_bytes = (4 * nc * len(cols) * 8 + (1 + int(n_boot)) * ng * len(cols) * 8
                   + 2 * nc * int(n_boot) * np.dtype(np.intp).itemsize
                   + 2 * pair_count * nlr * 8 + 12 * pair_count * 8)
    # Python row dictionaries, scalar objects, DataFrames, indices, masks,
    # groupby/reindex copies and pathway/network grids coexist with the tensors.
    # Account for identifier lengths as well as conservative per-row overhead.
    max_text = sum(max(len(str(v).encode("utf-8")) for v in values)
                   for values in (r.interaction_id, r.pathway_name, groups, groups))
    table_rows = pair_count * (nlr + npw + 1) + ng
    table_bytes = table_rows * (1024 + max_text)
    estimate = array_bytes + table_bytes
    if estimate > budget: raise MemoryError("planned communication arrays and result tables exceed max_memory_bytes")
    full_max = float(x.max()) if sparse.issparse(x) else float(np.asarray(x).max())
    if full_max <= 0: raise ValueError("selected signaling expression has zero maximum")
    sub = x[:, cols].astype(float).toarray() if sparse.issparse(x) else np.asarray(x[:, cols], dtype=float).copy()
    if sub.nbytes + ng * len(cols) * 8 > budget: raise MemoryError("restricted expression matrix exceeds max_memory_bytes")
    sub /= full_max
    local = {g:i for i,g in enumerate(sorted(needed))}; avg = _group_average(sub, labels, groups, aggregator)
    rng = np.random.default_rng(random_seed); permutations = np.column_stack([rng.permutation(nc) for _ in range(int(n_boot))])
    # Permuted group averages do not depend on the interaction: compute each once
    # (as CellChat does), not once per interaction.
    boots = [_group_average(sub, labels[permutations[:, b]], groups, aggregator) for b in range(int(n_boot))]
    prob = np.empty((ng, ng, len(r)), float); pval = np.ones_like(prob)
    for i, (_, row) in enumerate(r.iterrows()):
        obs = _score(avg, row, local, kh, hill_n)
        if population_size:
            obs = obs * np.outer(population_fraction, population_fraction)
        prob[:, :, i] = obs
        hits = np.zeros((ng, ng), dtype=np.int64)
        for boot in boots:
            permutation_score = _score(boot, row, local, kh, hill_n)
            if population_size:
                permutation_score = permutation_score * np.outer(population_fraction, population_fraction)
            hits += permutation_score > obs
        pval[:, :, i] = hits / int(n_boot)
        pval[:, :, i][obs == 0] = 1
    if min_cells_per_group is not None:
        excluded = group_sizes <= min_cells_per_group
        prob[excluded, :, :] = 0
        prob[:, excluded, :] = 0
    rows = [{"interaction_id": row.interaction_id, "source": s, "target": t, "pathway_name": row.pathway_name, "prob": prob[si,ti,i], "p_value": pval[si,ti,i], "significant": bool(prob[si,ti,i] > 0 and pval[si,ti,i] < threshold)} for i, (_, row) in enumerate(r.iterrows()) for si,s in enumerate(groups) for ti,t in enumerate(groups)]
    interactions = pd.DataFrame(rows)
    # Preserve the complete source-target-pathway grid, including true zeros.
    grid = pd.MultiIndex.from_product([groups, groups, pd.Index(r.pathway_name.unique())], names=["source","target","pathway_name"])
    sig = interactions.loc[interactions.significant & (interactions.prob > 0)]
    # CellChat pathways retain p == threshold; aggregateNet uses strict p < threshold.
    pathway_sig = interactions.loc[(interactions.p_value <= threshold) & (interactions.prob > 0)]
    pathways = pathway_sig.groupby(["source","target","pathway_name"], as_index=True).prob.sum().reindex(grid, fill_value=0).rename("prob").reset_index()
    netgrid = pd.MultiIndex.from_product([groups, groups], names=["source","target"])
    net = sig.groupby(["source","target"]).agg(count=("interaction_id","size"), weight=("prob","sum")).reindex(netgrid, fill_value=0).reset_index()
    return {"interactions": interactions, "pathways": pathways, "network": net, "group_sizes": pd.DataFrame({"group":groups,"n_cells":group_sizes.astype(int)}), "provenance": {"cellchat_source_commit":_CELLCHAT_COMMIT,"cellchat_license":"GPL-3","source":source,"species":species,"groupby":groupby,"aggregator":aggregator,"Kh":kh,"hill_n":hill_n,"nboot":int(n_boot),"seed":int(random_seed),"population_size":bool(population_size),"min_cells_per_group":None if min_cells_per_group is None else int(min_cells_per_group),"inference_unit":"cell-label permutation; not biological replicates"}}

# Native DB APIs are separate from the historical caller-flattened estimator.
from sctidy.communication._cellchat_native import (  # noqa: F401  (public re-export)
    flatten_cellchat_db,
    import_cellchat_db,
    select_cellchat_resource,
)


@sctidy_io
@single_threaded
def infer_cellchat_native(data, *, selection, source=None, groupby=None, species=None, **kwargs):
    """Bridge a native selected resource, scaling by the full data.signaling universe.

    Native cofactor rows resolve to groups of genes. In the pinned RNA equations
    their factors are products of per-gene functions of group-averaged expression,
    not a function of a multi-gene average. No group is replaced by a mean.

    Parameters
    ----------
    data : required
        In-memory ``AnnData`` or ``sctidy_object``, the same data used to build the selection.
    selection : required
        Dict returned by ``select_cellchat_resource``, containing the database tables and metadata,
        provenance, ``signaling_genes`` and ``selected_interactions``. Its cell labels and
        signaling axis must match ``data``; otherwise rerun the selection.
    source : default None
        Expression matrix (``'X'``, ``'raw'`` or ``'layer:<key>'``). ``None`` uses the source
        recorded in the selection (``selection['provenance']['source']``); an explicit source must
        match it.
    groupby : default None
        ``obs`` column with the cell-group labels. It must match the selection's ``groupby``.
        ``None`` uses the selection's grouping (``selection['provenance']['groupby']``); an
        explicit value must match it.
    species : default None
        ``'human'`` or ``'mouse'``, and it must match the database species. ``None`` uses the
        species recorded on the object (or its Ensembl gene IDs) and raises when it is unknown.
    **kwargs
        Forwarded to ``infer_cellchat_communication``, for example ``n_boot``, ``random_seed``,
        ``threshold`` or ``max_memory_bytes``. ``max_memory_bytes`` (default ``512 * 1024 ** 2``)
        also bounds the native bridge.

    Returns
    -------
    ``dict`` with the same keys as ``infer_cellchat_communication`` (``interactions``,
    ``pathways``, ``network``, ``group_sizes``, ``provenance``). Extra provenance entries describe
    the native selection.

    Examples
    --------
    >>> from sctidy.communication.cellchat import infer_cellchat_native
    >>> cellchat_res = infer_cellchat_native(adata, selection=cellchat_selection, source='layer:lognorm', groupby='celltype', species='human', n_boot=100)
    """
    from sctidy.communication._cellchat_native import _flatten_interactions
    if source is None:      # the source the selection was built from
        source = selection['provenance']['source']
    if groupby is None:     # the grouping the selection was built from
        groupby = selection['provenance']['groupby']
    species = resolve_species(species, data, caller="infer_cellchat_native")
    db = import_cellchat_db(species=species, metadata=selection['database']['metadata'],
                            tables=selection['database']['tables'])
    a, x, genes = _matrix(data, source)
    if selection['provenance']['source'] != source or selection['provenance']['groupby'] != groupby:
        raise ValueError('selection source/groupby mismatch')
    if groupby not in a.obs:
        raise ValueError('unknown groupby')
    previous_labels = dict(zip(selection['provenance']['cell_ids'], selection['provenance']['cell_labels']))
    if set(a.obs_names) != set(previous_labels) or any(previous_labels[k] != v for k,v in zip(a.obs_names,a.obs[groupby])):
        raise ValueError('selection cell axis/labels differ; rerun selection')
    universe = tuple(genes[genes.isin(db['signaling_genes'])])
    if set(universe) != set(selection['signaling_genes']):
        raise ValueError('selection signaling axis differs from current source; rerun selection')
    chosen = selection['selected_interactions']
    if chosen.empty:
        raise ValueError('no selected interactions to infer')
    if not chosen.index.is_unique or not chosen.index.isin(db['tables']['interaction'].index).all():
        raise ValueError('invalid selected native interaction IDs')
    pd.testing.assert_frame_equal(chosen, db['tables']['interaction'].loc[chosen.index])
    # Cofactor members are intersected with rownames(data.signaling), as in the pinned source.
    rows = _flatten_interactions(db['tables'], chosen, set(universe))
    if len(rows) != len(chosen):
        raise ValueError('absent complex subunits in selected interaction')
    cols = genes.get_indexer(universe)
    # Only the signaling axis is materialized; no all-source densification.
    bridge_budget = _bytes_budget(kwargs.get('max_memory_bytes', 512 * 1024 ** 2))
    bridge_bytes = (x.data.nbytes + x.indices.nbytes + x.indptr.nbytes if sparse.issparse(x)
                    else a.n_obs * len(cols) * np.dtype(x.dtype).itemsize)
    if bridge_bytes > bridge_budget:
        raise MemoryError('native signaling bridge exceeds max_memory_bytes')
    restricted = ad.AnnData(X=x[:, cols], obs=a.obs.copy(), var=pd.DataFrame(index=universe))
    _registry.update_root(restricted, {_registry.SOURCES: {'X': {'kind': 'normalized'}}})
    result = infer_cellchat_communication(restricted, source='X', groupby=groupby,
                 species=species, resource=pd.DataFrame(rows), **kwargs)
    result['provenance'].update({'source': source, 'native_db': db['metadata'],
        'selection': selection['provenance'], 'scaling_universe': 'all available database signaling genes',
        'n_signaling_genes': len(universe), 'native_cofactor_math': 'product of per-gene factors after group aggregation'})
    return result


@single_threaded
def summarize_cellchat_pathways(result):
    """Returns the pathway-level table of a CellChat result.

    Parameters
    ----------
    result : required
        Result dict from ``infer_cellchat_communication`` or ``infer_cellchat_native``.

    Returns
    -------
    ``pandas.DataFrame``, a deep copy of ``result["pathways"]`` (``source``, ``target``,
    ``pathway_name``, ``prob``).

    Examples
    --------
    >>> from sctidy.communication.cellchat import summarize_cellchat_pathways
    >>> pathways = summarize_cellchat_pathways(cellchat_res)
    """
    return result["pathways"].copy(deep=True)
@single_threaded
def summarize_cellchat_network(result):
    """Returns the aggregated group-to-group network of a CellChat result.

    Parameters
    ----------
    result : required
        Result dict from ``infer_cellchat_communication`` or ``infer_cellchat_native``.

    Returns
    -------
    ``pandas.DataFrame``, a deep copy of ``result["network"]`` (``source``, ``target``, ``count``,
    ``weight``).

    Examples
    --------
    >>> from sctidy.communication.cellchat import summarize_cellchat_network
    >>> network = summarize_cellchat_network(cellchat_res)
    """
    return result["network"].copy(deep=True)
