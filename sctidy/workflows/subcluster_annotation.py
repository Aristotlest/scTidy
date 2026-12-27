"""Annotate subclusters of a target group against a reference state table.

``rerun_subclustering`` reintegrates and reclusters the target cells; each resolution is
scored against the reference consensus profiles (``estimate_reference_similarity``) and
called (``annotate_by_similarity``). The default (stability centre by default) resolution
is written back to the parent object as three obs columns and one uns record.
"""
from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from sctidy.annotation.reference_similarity import (
    _similarity_table, _symmetric_limit, annotate_by_similarity, estimate_reference_similarity,
)
from sctidy.core import _registry
from sctidy.core._adata_utils import _detach
from sctidy.core._api_utils import accepts_sctidy_object
from sctidy.core._idents import resolve_groupby
from sctidy.core._threads import single_threaded
from sctidy.core.single_cell import _shared_copy, _writable
from sctidy.pp import scanpy_workflow as _prep
from sctidy._utils.typing import Data

__all__ = ['annotate_subclusters_by_similarity', 'annotate_celltype_subclusters',
           'plot_subcluster_similarity']

# Aggregate table keys of the ``annotate_celltype_subclusters`` result (DataFrames beside the
# per-celltype ``sctidy_object`` entries).
_SUMMARY_KEYS = ('summary', 'annotations', 'resolution_summary', 'resolution_ari', 'cell_states')


def _required_support(support, bundle_support):
    """The support table: explicit ``support`` or the one of a reference bundle."""
    if support is None:
        support = bundle_support
    if support is None:
        raise ValueError('support is required for a plain reference; pass a support table or a '
                         'reference bundle returned by read_reference')
    return support


def _column_name(value, default, label):
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty string')
    return value


def _cell_state_scores(child, genes, ref_prof):
    """Per-cell Spearman correlation of the lognorm layer with each reference state."""
    gene_idx = [child.var_names.get_loc(g) for g in genes]
    X = child.layers['lognorm'][:, gene_idx]
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)
    cell_rank = rankdata(X, axis=1)
    ref = ref_prof.loc[:, genes].to_numpy(dtype=np.float64)
    ref_rank = rankdata(ref, axis=1)
    c = cell_rank - cell_rank.mean(axis=1, keepdims=True)
    r = ref_rank - ref_rank.mean(axis=1, keepdims=True)
    c_norm = np.linalg.norm(c, axis=1, keepdims=True)
    r_norm = np.linalg.norm(r, axis=1, keepdims=True)
    c = np.divide(c, c_norm, out=np.zeros_like(c), where=c_norm != 0)
    r = np.divide(r, r_norm, out=np.zeros_like(r), where=r_norm != 0)
    scores = c @ r.T
    return pd.DataFrame(scores, index=child.obs_names, columns=list(ref_prof.index))


@single_threaded
def annotate_subclusters_by_similarity(
        data: Data, *, groupby=None, groups, reference, support=None,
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
        inplace=False) -> Data:
    """Annotate subclusters of the selected groups against a reference state table.

    The selected cells are reintegrated and reclustered with ``rerun_subclustering``; each
    resolution column is compared with the reference with
    ``estimate_reference_similarity`` and called with ``annotate_by_similarity``. The default
    resolution (``'stability'``, a number or ``None``) result is written back to the full
    object as ``state_column``, ``subcluster_column`` and ``score_column`` and recorded in
    ``uns['sctidy']['subcluster_annotation']``. No files are written.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned).
    groupby : default None
        Existing obs column holding group labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``) and raises when none is recorded.
    groups : required
        Nonempty sequence of unique labels of the target cell type(s); several groups are clustered
        together as in ``rerun_subclustering``.
    reference : required
        Reference pseudobulk unit AnnData, as in ``estimate_reference_similarity`` (raw counts in
        ``X`` or ``reference_source``; obs ``reference_cell_type_column``,
        ``reference_dataset_column`` and ``reference_n_cells_column``), or a reference bundle
        returned by ``read_reference`` (a standard reference resolves ``reference_source=None`` to
        ``X``).
    support : default None
        Reference support table, as in ``annotate_by_similarity``; ``None`` uses the ``'support'``
        entry of a reference bundle and raises ``ValueError`` for a plain reference object.
    resolutions : default None
        Optional explicit sequence of unique positive resolutions; ``None`` builds the grid from
        ``resolution_start``, ``resolution_end`` and ``resolution_step``.
    source : default None
        Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``); ``None`` uses the source
        of the parent's ``run_samples_integration`` record, else the registered raw-counts source.
    route : default None
        ``'seurat'`` or ``'scanpy'`` for integration and clustering; ``None`` follows the workflow.
    batch_column : default None
        Obs column of batch labels for the HVG consensus and Harmony; ``None`` uses the parent's
        ``run_samples_integration`` batch column, else ``'sample_id'``.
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
        stability-centre column (highest median pairwise adjusted Rand index among the resolution
        columns), a positive number selects the matching resolution and ``None`` keeps the last
        resolution.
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
        Output obs column of the subcluster label; ``None`` derives ``<target>_state_subcluster``.
        Must be a nonempty name absent from ``obs`` and distinct from the other two columns.
    score_column : default None
        Output obs column of the per-cell score; ``None`` derives ``<target>_state_score``. Must be
        a nonempty name absent from ``obs`` and distinct from the other two columns.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with all cells and the three obs columns (``<target>_state``
    categorical with the reference states plus ``'uncertain'``, ``<target>_state_subcluster``
    categorical in the selected column's category order, ``<target>_state_score`` float64;
    non-target cells missing), and ``uns['sctidy']['subcluster_annotation']`` with ``groupby``,
    ``groups``, ``target_label``, ``state_column``, ``subcluster_column``, ``score_column``,
    ``selected_column``, ``selected_resolution``, ``resolution_selection``, ``resolution_summary``,
    ``ari_matrix``, ``annotations``, ``similarity``, ``similarities``, ``states``, ``n_cells``,
    ``n_genes``, ``parameters`` and ``reference`` (``similarity`` is the selected resolution's
    subcluster-by-reference similarity DataFrame and ``similarities`` maps every resolution column
    to its similarity DataFrame). No files written.

    Examples
    --------
    >>> from sctidy.workflows.subcluster_annotation import annotate_subclusters_by_similarity
    >>> adata = annotate_subclusters_by_similarity(adata, groupby='celltype', groups=['T cell'], reference=ref, support=support, source='layer:counts', reference_source='X')
    """
    from sctidy.core._reference import unpack_reference
    from sctidy.core.tidy_object import sctidy_object
    reference, bundle_support, _ = unpack_reference(reference)
    support = _required_support(support, bundle_support)
    inplace = _prep._bool(inplace, 'inplace')
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    _writable(a, not inplace)
    groupby = resolve_groupby(data, groupby, caller='annotate_subclusters_by_similarity')
    from sctidy.core._api_utils import is_name_sequence
    if not is_name_sequence(groups) or len(groups) == 0:
        raise ValueError('groups must be a nonempty sequence')
    target = '+'.join(str(g) for g in groups)
    state_column = _column_name(state_column, f'{target}_state', 'state_column')
    subcluster_column = _column_name(subcluster_column, f'{target}_state_subcluster',
                                     'subcluster_column')
    score_column = _column_name(score_column, f'{target}_state_score', 'score_column')
    names = [state_column, subcluster_column, score_column]
    if len(set(names)) != 3:
        raise ValueError(f'state_column, subcluster_column and score_column must be distinct: '
                         f'{names}')
    existing = [n for n in names if n in a.obs]
    if existing:
        raise ValueError(f'column(s) {existing} already exist in obs; pass other names')

    from sctidy.workflows.samples_workflow import rerun_subclustering
    child = rerun_subclustering(
        a, groupby=groupby, groups=groups, resolutions=resolutions, source=source, route=route,
        batch_column=batch_column, n_top_genes=n_top_genes, exclude_genes=exclude_genes,
        exclude_sex_genes=exclude_sex_genes, run_cell_cycle=run_cell_cycle, s_genes=s_genes,
        g2m_genes=g2m_genes, vars_to_regress=vars_to_regress, harmony_lambda=harmony_lambda,
        dims=dims, resolution_start=resolution_start, resolution_end=resolution_end,
        resolution_step=resolution_step, cluster_method=cluster_method,
        leiden_method=leiden_method, cluster_prefix=cluster_prefix,
        default_resolution=default_resolution, umap_min_dist=umap_min_dist,
        n_neighbors=n_neighbors, spread=spread, random_seed=random_seed,
        max_dense_bytes=max_dense_bytes)
    sub = _registry.section(child, _registry.SUBCLUSTER)
    columns = list(sub['cluster_columns'])
    values = [float(v) for v in
              _registry.section(child, _registry.WORKFLOWS)['run_samples_clustering']['resolutions']]
    selected = _registry.section(child, _registry.DEFAULTS)['idents']
    if selected not in columns:
        raise ValueError(f'the active identity {selected!r} is not a resolution column')
    resolution_selection = sub.get('resolution_selection')
    sample_column = sub['batch_column'] if sample_column is None else sample_column
    child_source = sub['source']

    results, annotations, rows = {}, {}, []
    for col, res_value in zip(columns, values):
        res = estimate_reference_similarity(
            child, reference, sample_column=sample_column, cell_type_column=col,
            source=child_source, reference_source=reference_source,
            reference_cell_type_column=reference_cell_type_column,
            reference_dataset_column=reference_dataset_column,
            reference_n_cells_column=reference_n_cells_column,
            min_reference_cells=min_reference_cells, min_query_cells=min_query_cells,
            n_top_genes=n_top_genes, exclude_technical_genes=exclude_technical_genes,
            n_top_matches=n_top_matches)
        ann = annotate_by_similarity(
            res, support, dataset_column=dataset_column, lodo_column=lodo_column,
            tier_column=tier_column, compartment_column=compartment_column,
            strong_margin=strong_margin, moderate_margin=moderate_margin,
            min_datasets=min_datasets, min_agree=min_agree)
        results[col] = res
        annotations[col] = ann
        row = {
            'resolution': res_value, 'column': col,
            'n_clusters': int(len(ann)), 'n_cells': int(ann['n_cells'].sum()),
            'n_strong': int((ann['call_confidence'] == 'strong').sum()),
            'n_moderate': int((ann['call_confidence'] == 'moderate').sum()),
            'n_weak': int((ann['call_confidence'] == 'weak').sum()),
        }
        for s in res['reference_profile'].index:
            row[f'n_call_{s}'] = int((ann['similarity_call'] == s).sum())
        row['median_margin'] = round(float(ann['margin_top1_top2'].median()), 3)
        row['max_margin'] = round(float(ann['margin_top1_top2'].max()), 3)
        rows.append(row)
    resolution_summary = pd.DataFrame(rows)

    from sklearn.metrics import adjusted_rand_score
    ari_matrix = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    arrays = [child.obs[c].astype(str).to_numpy() for c in columns]
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = adjusted_rand_score(arrays[i], arrays[j])
            ari_matrix.iloc[i, j] = ari_matrix.iloc[j, i] = value
    ari_matrix = ari_matrix.round(4)

    res_sel = results[selected]
    genes = list(res_sel['genes'])
    ref_prof = res_sel['reference_profile']
    corr = _cell_state_scores(child, genes, ref_prof)
    ann_sel = annotations[selected].set_index('query_cell_type')
    labels = child.obs[selected].astype(str)
    called = labels.map(ann_sel['similarity_call'])
    top2 = labels.map(ann_sel['top2_ref_type'])
    confidence = labels.map(ann_sel['call_confidence'])
    states = list(ref_prof.index)
    pos = {s: i for i, s in enumerate(states)}
    arr = corr.to_numpy(dtype=np.float64)
    n = len(corr)
    ci = called.map(pos).to_numpy(dtype=float)
    ti = top2.map(pos).to_numpy(dtype=float)
    valid = np.isfinite(ci) & np.isfinite(ti)
    scores = np.full(n, np.nan, dtype=np.float64)
    idx = np.arange(n)
    if valid.any():
        c_idx = ci[valid].astype(int)
        t_idx = ti[valid].astype(int)
        scores[valid] = arr[idx[valid], c_idx] - arr[idx[valid], t_idx]
    called_state = np.where(confidence.isin(['strong', 'moderate']), called.astype(object),
                            'uncertain')

    out = a if inplace else _detach(_shared_copy(a))
    state_cats = list(dict.fromkeys(states + ['uncertain']))
    sub_cats = [str(v) for v in child.obs[selected].cat.categories]
    fill = pd.Series(np.nan, index=out.obs_names, dtype=object)
    fill.loc[child.obs_names] = called_state
    out.obs[state_column] = pd.Categorical(fill, categories=state_cats)
    fill = pd.Series(np.nan, index=out.obs_names, dtype=object)
    fill.loc[child.obs_names] = labels.to_numpy()
    out.obs[subcluster_column] = pd.Categorical(fill, categories=sub_cats)
    fill = pd.Series(np.nan, index=out.obs_names, dtype=np.float64)
    fill.loc[child.obs_names] = scores
    out.obs[score_column] = fill.astype(np.float64)

    parameters = {
        'groupby': groupby, 'groups': list(groups), 'target_label': target,
        'resolutions': resolutions, 'source': source, 'route': route,
        'batch_column': batch_column, 'n_top_genes': n_top_genes,
        'exclude_genes': exclude_genes, 'exclude_sex_genes': exclude_sex_genes,
        'run_cell_cycle': run_cell_cycle, 's_genes': s_genes, 'g2m_genes': g2m_genes,
        'vars_to_regress': vars_to_regress, 'harmony_lambda': harmony_lambda, 'dims': dims,
        'resolution_start': resolution_start, 'resolution_end': resolution_end,
        'resolution_step': resolution_step, 'cluster_method': cluster_method,
        'leiden_method': leiden_method, 'cluster_prefix': cluster_prefix,
        'default_resolution': default_resolution, 'umap_min_dist': umap_min_dist,
        'n_neighbors': n_neighbors, 'spread': spread, 'random_seed': random_seed,
        'max_dense_bytes': max_dense_bytes, 'sample_column': sample_column,
        'reference_source': reference_source,
        'reference_cell_type_column': reference_cell_type_column,
        'reference_dataset_column': reference_dataset_column,
        'reference_n_cells_column': reference_n_cells_column,
        'min_reference_cells': min_reference_cells, 'min_query_cells': min_query_cells,
        'exclude_technical_genes': exclude_technical_genes, 'n_top_matches': n_top_matches,
        'dataset_column': dataset_column, 'lodo_column': lodo_column,
        'tier_column': tier_column, 'compartment_column': compartment_column,
        'strong_margin': strong_margin, 'moderate_margin': moderate_margin,
        'min_datasets': min_datasets, 'min_agree': min_agree,
    }
    _registry.set_field(out, _registry.SUBCLUSTER_ANNOTATION, {
        'groupby': groupby, 'groups': list(groups), 'target_label': target,
        'state_column': state_column, 'subcluster_column': subcluster_column,
        'score_column': score_column, 'selected_column': selected,
        'selected_resolution': float(values[columns.index(selected)]),
        'resolution_selection': resolution_selection,
        'resolution_summary': resolution_summary, 'ari_matrix': ari_matrix,
        'annotations': annotations,
        'similarity': results[selected]['similarity'].copy(),
        'similarities': {col: res['similarity'].copy() for col, res in results.items()},
        'states': states,
        'n_cells': int(child.n_obs), 'n_genes': int(len(genes)),
        'parameters': parameters,
        'reference': {'n_states': int(len(states)), 'states': list(states)},
    })
    if inplace:
        return data
    return sctidy_object(out) if wrapped else out


@single_threaded
@accepts_sctidy_object
def annotate_celltype_subclusters(
        data: Data, *, groupby=None, celltypes=None, invert=False, reference, support=None,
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
        min_datasets=5, min_agree=0.5):
    """Annotate the subclusters of several cell types against a reference state table.

    Runs ``annotate_subclusters_by_similarity`` once per selected cell type, each time on the
    unmodified input object, and returns one ``sctidy_object`` per cell type holding only that
    type's cells. ``data`` is never modified. No files are written.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object; never modified.
    groupby : default None
        Existing obs column holding cell type labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``) and raises when none is recorded.
    celltypes : default None
        Optional nonempty sequence of unique strings; labels of ``obs[groupby]`` to annotate, in
        this order. ``None`` keeps every label of ``obs[groupby]`` in order of appearance.
    invert : default False
        Bool; ``True`` keeps the complement of ``celltypes`` in ``obs[groupby]`` appearance order.
        Requires ``celltypes``; an empty complement raises ``ValueError``.
    reference : required
        Reference pseudobulk unit AnnData, as in ``estimate_reference_similarity``, or a reference
        bundle returned by ``read_reference`` (a standard reference resolves
        ``reference_source=None`` to ``X``).
    support : default None
        Reference support table, as in ``annotate_by_similarity``; ``None`` uses the ``'support'``
        entry of a reference bundle and raises ``ValueError`` for a plain reference object.
    resolutions : default None
        Optional explicit sequence of unique positive resolutions; ``None`` builds the grid from
        ``resolution_start``, ``resolution_end`` and ``resolution_step``.
    source : default None
        Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``).
    route : default None
        ``'seurat'`` or ``'scanpy'`` for integration and clustering; ``None`` follows the workflow.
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
        Obs column of samples for the similarity and the ``sample_id`` column of ``cell_states``;
        ``None`` uses the resolved ``batch_column``.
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
    ``sctidy_dict`` keyed by the selected cell type strings, in selection order, followed by five
    aggregate DataFrame keys. Each cell type maps to a ``sctidy_object`` with the cells of that
    cell type only (input order), the original obs columns plus ``<ct>_state``,
    ``<ct>_state_subcluster`` (the selected stable resolution's subcluster labels) and
    ``<ct>_state_score``, and ``uns['sctidy']['subcluster_annotation']`` as written by
    ``annotate_subclusters_by_similarity`` (``selected_column``, ``selected_resolution``,
    ``resolution_summary``, ``ari_matrix``, ``annotations``, ``similarity``, ``n_cells``,
    ``parameters``, ...). The aggregate keys are ``summary`` (one row per cell type: ``celltype``,
    ``n_cells``, ``selected_resolution``, ``selected_column``, ``n_clusters``,
    ``n_clusters_annotated``, ``n_strong``, ``n_moderate``, ``n_weak``, ``n_uncertain_cells``,
    ``median_margin``, ``max_margin``, ``states_called``), ``annotations`` (concatenated
    selected-resolution annotation tables with a leading ``celltype`` column),
    ``resolution_summary`` (concatenated resolution summaries with a leading ``celltype`` column),
    ``resolution_ari`` (long table ``celltype``, ``column_a``, ``column_b``, ``ari`` for every
    resolution pair) and ``cell_states`` (one row per input cell, indexed by ``cell_id``:
    ``celltype``, ``sample_id``, ``subcluster``, ``state``, ``score``; cells of unselected cell
    types are absent). A selected cell type label equal to one of those five keys raises
    ``ValueError``. No files written.

    Examples
    --------
    >>> from sctidy.workflows.subcluster_annotation import annotate_celltype_subclusters
    >>> res = annotate_celltype_subclusters(adata, groupby='celltype', celltypes=['T cell', 'B cell'], reference=ref, support=support, source='layer:counts', reference_source='X')
    """
    from sctidy.core._api_utils import is_name_sequence
    from sctidy.core._reference import unpack_reference
    from sctidy.core.tidy_dict import sctidy_dict
    from sctidy.core.tidy_object import sctidy_object
    reference, bundle_support, _ = unpack_reference(reference)
    support = _required_support(support, bundle_support)
    invert = _prep._bool(invert, 'invert')
    if celltypes is not None:
        if not is_name_sequence(celltypes) or len(celltypes) == 0 or \
                len(set(celltypes)) != len(celltypes) or \
                not all(isinstance(c, str) for c in celltypes):
            raise ValueError('celltypes must be a nonempty sequence of unique strings')
        celltypes = list(celltypes)
    elif invert:
        raise ValueError('invert=True requires celltypes')
    groupby = resolve_groupby(data, groupby, caller='annotate_celltype_subclusters')
    base_obs = data.obs
    if groupby not in base_obs.columns:
        raise ValueError(f'groupby column {groupby!r} is not in obs')
    labels = base_obs[groupby].astype(str)
    order = list(dict.fromkeys(labels.unique()))
    if celltypes is not None:
        missing = [ct for ct in celltypes if ct not in set(order)]
        if missing:
            raise ValueError(f'celltype(s) {missing} not found in obs[{groupby!r}]')
    if invert:
        chosen = [ct for ct in order if ct not in set(celltypes)]
        if not chosen:
            raise ValueError('invert=True leaves no cell type to annotate')
    elif celltypes is None:
        chosen = list(order)
    else:
        chosen = list(celltypes)
    conflicts = [f'{ct}{suffix}' for ct in chosen
                 for suffix in ('_state', '_state_subcluster', '_state_score')
                 if f'{ct}{suffix}' in base_obs.columns]
    if conflicts:
        raise ValueError(f'column(s) {conflicts} already exist in obs')
    reserved = [ct for ct in chosen if ct in _SUMMARY_KEYS]
    if reserved:
        raise ValueError(f'celltype label(s) {reserved} collide with reserved result key(s) '
                         f'{list(_SUMMARY_KEYS)}')

    result = sctidy_dict()
    summary_rows, ann_parts, rsum_parts, ari_rows, state_parts = [], [], [], [], []
    for ct in chosen:
        full = annotate_subclusters_by_similarity(
            data, groupby=groupby, groups=[ct], reference=reference, support=support,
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
        rec = _registry.section(full, _registry.SUBCLUSTER_ANNOTATION, strict=True)
        obj = sctidy_object(full)
        obs = obj.adata.obs
        ids = list(obs.index[obs[groupby].astype(str) == ct])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            sub = obj.subset_by_ids(obs_ids=ids)
        if _registry.section(sub, _registry.SUBCLUSTER_ANNOTATION) is not rec:
            _registry.set_field(sub, _registry.SUBCLUSTER_ANNOTATION, rec)
        obs = sub.adata.obs
        selected = rec['selected_column']
        picked = rec['resolution_summary'].set_index('column').loc[selected]
        ann = rec['annotations'][selected].copy()
        ann.insert(0, 'celltype', ct)
        ann_parts.append(ann)
        states = obs[rec['state_column']].astype(str)
        summary_rows.append({
            'celltype': ct, 'n_cells': int(rec['n_cells']),
            'selected_resolution': float(rec['selected_resolution']),
            'selected_column': selected, 'n_clusters': int(picked['n_clusters']),
            'n_clusters_annotated': int(len(ann)),
            'n_strong': int(picked['n_strong']), 'n_moderate': int(picked['n_moderate']),
            'n_weak': int(picked['n_weak']),
            'n_uncertain_cells': int((states == 'uncertain').sum()),
            'median_margin': float(picked['median_margin']),
            'max_margin': float(picked['max_margin']),
            'states_called': '; '.join(sorted(ann['similarity_call'].astype(str).unique())),
        })
        rs = rec['resolution_summary'].copy()
        rs.insert(0, 'celltype', ct)
        rsum_parts.append(rs)
        ari = rec['ari_matrix']
        for i in range(len(ari)):
            for j in range(i, len(ari.columns)):
                ari_rows.append({'celltype': ct, 'column_a': ari.index[i],
                                 'column_b': ari.columns[j], 'ari': float(ari.iloc[i, j])})
        sample_col = rec['parameters']['sample_column']
        state_parts.append(pd.DataFrame({
            'celltype': ct,
            'sample_id': obs[sample_col].astype(str),
            'subcluster': obs[rec['subcluster_column']].astype(str),
            'state': states,
            'score': obs[rec['score_column']].astype(float),
        }, index=obs.index.astype(str)))
        result[ct] = sub
    result['summary'] = pd.DataFrame(summary_rows, columns=[
        'celltype', 'n_cells', 'selected_resolution', 'selected_column', 'n_clusters',
        'n_clusters_annotated', 'n_strong', 'n_moderate', 'n_weak', 'n_uncertain_cells',
        'median_margin', 'max_margin', 'states_called'])
    result['annotations'] = pd.concat(ann_parts)
    result['resolution_summary'] = pd.concat(rsum_parts, ignore_index=True)
    result['resolution_ari'] = pd.DataFrame(ari_rows, columns=['celltype', 'column_a',
                                                               'column_b', 'ari'])
    result['cell_states'] = pd.concat(state_parts).reindex(
        pd.Index(base_obs.index.astype(str), name='cell_id'))
    return result


def _name_sequence(value, label):
    """Nonempty sequence of unique strings; a single string or mapping is rejected."""
    if isinstance(value, (str, bytes)) or isinstance(value, Mapping) \
            or not hasattr(value, '__iter__'):
        raise ValueError(f'{label} must be a sequence of unique strings')
    names = list(value)
    if not names:
        raise ValueError(f'{label} must not be empty')
    if not all(isinstance(name, str) for name in names):
        raise ValueError(f'{label} must contain strings only')
    if len(set(names)) != len(names):
        raise ValueError(f'{label} has duplicate names')
    return names


def _check_columns(names, frame, label):
    unknown = [name for name in names if name not in set(frame.columns)]
    if unknown:
        raise ValueError(f'{label} has unknown reference type(s): {unknown}')


def _checked_result(result):
    """Validated ``{celltype: (similarity, annotation table)}`` of a ``sctidy_dict`` result."""
    if not isinstance(result, Mapping) or not result:
        raise ValueError('result must be a nonempty Mapping {celltype: object}')
    tables = {}
    for celltype, value in result.items():
        if isinstance(celltype, str) and celltype in _SUMMARY_KEYS \
                and isinstance(value, pd.DataFrame):
            continue
        if not isinstance(celltype, str) or not celltype:
            raise ValueError(f'result keys must be nonempty strings: {celltype!r}')
        adata = _registry.as_adata(value)
        if adata is None:
            raise ValueError(f'result[{celltype!r}] has no uns Mapping')
        record = _registry.section(adata, _registry.SUBCLUSTER_ANNOTATION)
        if not record:
            raise ValueError(f'result[{celltype!r}] has no uns["sctidy"]["subcluster_annotation"] '
                             'record; run annotate_subclusters_by_similarity first')
        absent = [key for key in ('similarity', 'annotations', 'selected_column')
                  if key not in record]
        if absent:
            raise ValueError(f'record of {celltype!r} is missing key(s): {absent}')
        similarity = _similarity_table(record['similarity'], None, None)
        annotations = record['annotations']
        if not isinstance(annotations, Mapping) or \
                not all(isinstance(frame, pd.DataFrame) for frame in annotations.values()):
            raise ValueError(f'record of {celltype!r}: "annotations" must be a Mapping of '
                             'DataFrames')
        selected_column = record['selected_column']
        if not isinstance(selected_column, str) or selected_column not in annotations:
            raise ValueError(f'record of {celltype!r}: selected_column {selected_column!r} is not '
                             'in "annotations"')
        table = annotations[selected_column]
        missing = [name for name in ('similarity_call', 'top2_ref_type')
                   if name not in table.columns]
        if missing:
            raise ValueError(f'annotation table of {celltype!r} is missing column(s): {missing}')
        tables[celltype] = (similarity, table)
    if not tables:
        raise ValueError('result must contain at least one celltype object')
    return tables


def _related_reference_types(frame, annotations):
    """Related reference columns of one cell type, ordered by their column maximum."""
    wanted = set()
    for column in ('similarity_call', 'top2_ref_type'):
        for value in annotations[column]:
            if isinstance(value, str) and value.strip():
                wanted.add(value)
    names = [name for name in frame.columns if name in wanted]
    if not names:
        names = list(frame.columns)
    order = {name: position for position, name in enumerate(frame.columns)}
    best = {}
    for name in names:
        column = frame[name].to_numpy(dtype=float)
        finite = column[np.isfinite(column)]
        best[name] = float(finite.max()) if finite.size else -np.inf
    return sorted(names, key=lambda name: (-best[name], order[name]))


def _panel_columns(reference_types, selected, tables):
    """Displayed reference columns per selected cell type."""
    if reference_types is None:
        return {ct: _related_reference_types(tables[ct][0], tables[ct][1]) for ct in selected}
    if isinstance(reference_types, Mapping):
        unknown = [key for key in reference_types if key not in set(selected)]
        if unknown:
            raise ValueError(f'reference_types has unselected celltype key(s): {unknown}')
        missing = [ct for ct in selected if ct not in reference_types]
        if missing:
            raise ValueError(f'reference_types is missing celltype(s): {missing}')
        columns = {}
        for ct in selected:
            label = f'reference_types[{ct!r}]'
            names = _name_sequence(reference_types[ct], label)
            _check_columns(names, tables[ct][0], label)
            columns[ct] = names
        return columns
    names = _name_sequence(reference_types, 'reference_types')
    for ct in selected:
        _check_columns(names, tables[ct][0], 'reference_types')
    return {ct: list(names) for ct in selected}


@single_threaded
def plot_subcluster_similarity(result, *, celltypes=None, reference_types=None, ncol=None,
                               title=None, annotate=True, highlight_best=True,
                               axis_labels=True, legend_position='right', figsize=None,
                               show=True, save=None, dpi=300):
    """Heatmap panels of subcluster-by-reference similarity, one panel per cell type.

    Data come straight from the ``sctidy_dict`` returned by ``annotate_celltype_subclusters``:
    each panel draws ``obj.uns['sctidy']['subcluster_annotation']['similarity']`` (subclusters of
    the selected resolution as rows, reference types as columns) and uses
    ``obj.uns['sctidy']['subcluster_annotation']['annotations'][selected_column]`` (``selected_column``
    from ``obj.uns['sctidy']['subcluster_annotation']['selected_column']``) to pick the displayed
    reference columns. That annotation table belongs to the cell type itself and must hold
    ``similarity_call`` and ``top2_ref_type``. Values are drawn on a shared symmetric colour scale.

    Parameters
    ----------
    result : required
        Mapping returned by ``annotate_celltype_subclusters`` (``{celltype: sctidy_object}``, or
        plain AnnData values). Aggregate table entries under the keys ``summary``, ``annotations``,
        ``resolution_summary``, ``resolution_ari`` and ``cell_states`` whose values are DataFrames
        are ignored. Every other value must carry ``uns['sctidy']['subcluster_annotation']`` with
        ``'similarity'`` (nonempty numeric DataFrame without infinities or duplicate labels),
        ``'annotations'`` (``Mapping`` of DataFrames) and ``'selected_column'`` (a key of
        ``'annotations'`` whose table has ``similarity_call`` and ``top2_ref_type``). At least one
        celltype object is required. Never modified.
    celltypes : default None
        Sequence of unique cell type names to draw, in this order; unknown or duplicate names raise
        ``ValueError``. ``None`` draws every cell type of ``result`` in key order.
    reference_types : default None
        Reference columns to show. ``None`` derives them per cell type from the ``similarity_call``
        and ``top2_ref_type`` values of its annotation rows (falling back to all columns), ordered
        by decreasing column maximum. A sequence of unique column names applies the same order to
        every panel; a ``Mapping`` gives one such sequence per selected cell type. Names absent
        from a panel's matrix raise ``ValueError``.
    ncol : default None
        Positive integer number of panel columns; ``None`` uses ``min(3, n_panels)``.
    title : default None
        String heading; ``None`` draws no heading.
    annotate : default True
        Bool; write each value in its cell with two decimals.
    highlight_best : default True
        Bool; draw a black box on the highest value of each row among the displayed columns.
    axis_labels : default True
        Set ``False`` to hide axis labels, tick marks and tick text.
    legend_position : default 'right'
        Colour bar side: one of right, left, top, bottom or none.
    figsize : default None
        Positive finite ``(width, height)`` tuple in inches; ``None`` sizes the figure from the
        panel grid.
    show : default True
        Bool; display the figure once.
    save : default None
        Optional path of an image file to write.
    dpi : default 300
        Positive finite resolution of the saved image.

    Returns
    -------
    ``matplotlib.figure.Figure``. No file is written unless ``save`` is given.

    Examples
    --------
    >>> from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
    >>> fig = plot_subcluster_similarity(result, show=False)
    """
    tables = _checked_result(result)
    if celltypes is None:
        selected = list(tables)
    else:
        selected = _name_sequence(celltypes, 'celltypes')
        unknown = [ct for ct in selected if ct not in tables]
        if unknown:
            raise ValueError(f'unknown celltype(s): {unknown}')
    columns = _panel_columns(reference_types, selected, tables)
    if ncol is None:
        ncol = min(3, len(selected))
    elif isinstance(ncol, (bool, np.bool_)) or not isinstance(ncol, (int, np.integer)) \
            or int(ncol) < 1:
        raise ValueError('ncol must be a positive integer')
    else:
        ncol = int(ncol)
    for name, value in (('annotate', annotate), ('highlight_best', highlight_best)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be bool')
    annotate = bool(annotate)
    highlight_best = bool(highlight_best)

    panels = [(ct, _similarity_table(tables[ct][0], None, list(columns[ct])))
              for ct in selected]
    stacked = np.concatenate([table.to_numpy(dtype=float).ravel() for _, table in panels])
    limit = _symmetric_limit(stacked)
    nrow = int(np.ceil(len(panels) / ncol))
    if figsize is None:
        max_cols = max(table.shape[1] for _, table in panels)
        max_rows = max(table.shape[0] for _, table in panels)
        size = (max(5.0, 0.5 * ncol * max_cols + 2.0),
                max(3.0, 0.35 * nrow * max_rows + 1.2))
    else:
        size = figsize

    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from sctidy.plotting._plot_common import _plot_output
    with _plot_output(title, axis_labels, legend_position, figsize, show, save, dpi) as finish:
        fig = plt.figure(figsize=size, layout='constrained')
        grid = fig.add_gridspec(nrow, ncol)
        cmap = matplotlib.colormaps['RdBu_r'].copy()
        cmap.set_bad('lightgrey')
        axes, meshes = [], []
        for k, (ct, table) in enumerate(panels):
            values = table.to_numpy(dtype=float)
            n_rows, n_cols = values.shape
            label = 'subcluster_similarity' if k == 0 else f'subcluster_similarity_{k + 1}'
            ax = fig.add_subplot(grid[k // ncol, k % ncol], label=label)
            mesh = ax.pcolormesh(np.ma.masked_invalid(values), cmap=cmap, vmin=-limit,
                                 vmax=limit, edgecolors='white', linewidth=0.3)
            ax.set(xlim=(0, n_cols), ylim=(n_rows, 0))
            ax.set_xticks(np.arange(n_cols) + 0.5, [str(c) for c in table.columns],
                          rotation=90, fontsize=8)
            ax.set_yticks(np.arange(n_rows) + 0.5, [str(r) for r in table.index],
                          rotation=0, fontsize=9)
            ax.set_xlabel('' if table.columns.name is None else str(table.columns.name))
            ax.set_ylabel('' if table.index.name is None else str(table.index.name))
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(str(ct), fontsize=10)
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
                                               edgecolor='black', linewidth=1.8, clip_on=False,
                                               zorder=3))
            axes.append(ax)
            meshes.append(mesh)
        if legend_position != 'none':
            fig.colorbar(meshes[0], ax=axes, location=legend_position, shrink=0.8,
                         label='Similarity')
        return finish(fig)
