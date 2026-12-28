"""Evidence-bearing manual cell labels and post-annotation QC support tables.

Manual labels are user supplied; nothing is inferred from markers. The original
cluster column is preserved. Post-annotation summaries are descriptive counts and
never remove a cell or a cluster.
"""
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core import _registry
from sctidy.core._adata_utils import _memory_only
from sctidy.core.single_cell import set_metadata, _validate
from sctidy._utils.checks import _strings
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._idents import resolve_groupby


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise TypeError(f'{label} must be a mapping')
    result = {}
    for key, item in value.items():
        if pd.isna(key):
            raise ValueError(f'{label} keys cannot be missing')
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f'{label} values must be nonblank strings')
        result[key] = item
    return result


def _evidence(value):
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return _mapping(value, 'evidence')
    if isinstance(value, pd.DataFrame):
        if not {'group', 'evidence'}.issubset(value.columns):
            raise ValueError('evidence table requires group and evidence columns')
        if value['group'].isna().any() or value['group'].duplicated().any():
            raise ValueError('evidence groups must be unique and nonmissing')
        result = {}
        for key, item in zip(value['group'], value['evidence']):
            if pd.notna(item):
                if not isinstance(item, str) or not item.strip():
                    raise ValueError('evidence values must be nonblank strings or NA')
                result[key] = item
        return result
    raise TypeError('evidence must be None, a mapping, or a group/evidence DataFrame')


def _group_value(value):
    return '<NA>' if pd.isna(value) else value


@sctidy_io(wrap='input')
@single_threaded
def annotate_clusters(data, cluster_column, cluster_annotations, *,
                             annotation_column='cell_type', unmatched_value='original',
                             overwrite=True, inplace=False):
    """Map R-style cluster labels, including the explicit ``unassigned`` key.

    Missing values remain missing unless the reserved key is supplied. Numeric
    cluster IDs are matched as strings. Only annotation_column is written.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    cluster_column : required
        Existing ``obs`` column with cluster IDs; it is never overwritten.
    cluster_annotations : required
        Non-empty mapping of non-empty string cluster IDs to non-empty string labels; may include
        the key ``'unassigned'``.
    annotation_column : default 'cell_type'
        ``obs`` column to write; must differ from ``cluster_column``.
    unmatched_value : default 'original'
        Label for clusters absent from the mapping; ``'original'`` keeps the cluster ID, any other
        non-empty string is used as the label.
    overwrite : default True
        Python bool; if False, an existing ``annotation_column`` raises an error.
    inplace : default False
        Python bool; write into the input and return it instead of a copy.

    Returns
    -------
    Object of the input type (AnnData or ``sctidy_object``) with the annotation column added.

    Examples
    --------
    >>> from sctidy.annotation.manual_labels import annotate_clusters
    >>> adata = annotate_clusters(adata, 'seurat_louvain_res_0_5', {'0': 'T cells', '1': 'B cells', '2': 'Monocytes'}, annotation_column='cell_type')
    """
    from sctidy.core._adata_utils import _native_adata as _native
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    a = _native(data)
    if not isinstance(cluster_column, str) or cluster_column not in a.obs:
        raise ValueError('cluster_column must name existing metadata')
    if not isinstance(unmatched_value, str) or not unmatched_value:
        raise ValueError('unmatched_value must be a nonempty string')
    if (not isinstance(cluster_annotations, Mapping) or not cluster_annotations or
            any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                for k, v in cluster_annotations.items())):
        raise ValueError('cluster_annotations must map nonempty string IDs to labels')
    if annotation_column == cluster_column:
        raise ValueError('annotation_column must preserve cluster_column')
    values = []
    for value in a.obs[cluster_column]:
        missing = pd.isna(value)
        if missing or value == '':
            label = cluster_annotations.get('unassigned', pd.NA if missing else
                ('' if unmatched_value == 'original' else unmatched_value))
        else:
            key = str(int(value)) if isinstance(value, (float, np.floating)) and value.is_integer() else str(value)
            label = cluster_annotations.get(key, key if unmatched_value == 'original' else unmatched_value)
        values.append(label)
    frame = pd.DataFrame({'obs_id': a.obs_names, annotation_column: values})
    result = set_metadata(a, frame, columns=[annotation_column], overwrite=overwrite, inplace=inplace)
    return (data if inplace else sctidy_object(result)) if isinstance(data, sctidy_object) else result




@sctidy_io(wrap='input')
@single_threaded
def annotate_cells_manual(data, *, groupby=None, mapping, column, evidence=None,
                          unmapped='keep', uncertain_label='Uncertain',
                          overwrite=True, inplace=False):
    """Assign user-declared labels while recording mapping evidence.

    ``unmapped`` controls groups absent from ``mapping``: ``'keep'`` (default)
    retains the source label, ``'uncertain'`` uses ``uncertain_label``, ``'na'``
    writes NA, and ``'error'`` refuses. The source
    ``groupby`` column is never overwritten, so the original cluster label stays
    available. No marker-based automatic naming is performed.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``; views are rejected for in-place writes.
    groupby : default None
        Existing ``obs`` column with string group labels or NA (numeric labels are rejected).
        ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
        ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none is
        recorded.
    mapping : required
        Mapping of observed group labels to non-blank string labels; keys not present in
        ``groupby`` are rejected.
    column : required
        Output ``obs`` column; must differ from ``groupby``, ``'obs_id'`` and the active identity
        column.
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
    Object of the input type with the label column and the ``manual_annotation`` record (mapping
    table with ``group``, ``label``, ``evidence``, ``uncertain``, ``n_cells``).

    Examples
    --------
    >>> from sctidy.annotation.manual_labels import annotate_cells_manual
    >>> adata = annotate_cells_manual(adata, groupby='seurat_louvain_res_0_5', mapping={'0': 'T cells', '1': 'B cells'}, column='celltype_manual', evidence={'0': 'CD3E high', '1': 'MS4A1 high'})
    """
    groupby = resolve_groupby(data, groupby, caller='annotate_cells_manual')
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if not isinstance(unmapped, str) or unmapped not in ('uncertain', 'na', 'error', 'keep'):
        raise ValueError("unmapped must be 'uncertain', 'na', 'keep', or 'error'")
    if not isinstance(uncertain_label, str) or not uncertain_label.strip():
        raise ValueError('uncertain_label must be a nonblank string')
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected; use inplace=False')
    _validate(a)
    if not isinstance(groupby, str) or groupby not in a.obs:
        raise ValueError('unknown groupby column')
    if not isinstance(column, str) or not column.strip() or column == 'obs_id':
        raise ValueError('annotation column must be a nonempty non-ID name')
    if column == groupby:
        raise ValueError('annotation column must differ from groupby so original clusters are preserved')
    labels = _mapping(mapping, 'mapping')
    evidence_map = _evidence(evidence)
    _registry.root(a, strict=True)
    records = _registry.section(a, _registry.MANUAL_ANNOTATION, strict=True)
    defaults = _registry.section(a, _registry.DEFAULTS, strict=True)
    if column == defaults.get('idents'):
        raise ValueError('annotation output cannot overwrite active identities')
    if column in records and not overwrite:
        raise ValueError('existing annotation registry requires overwrite=True')
    values = []
    seen = set()
    rows = []
    unknown_keys = [key for key in labels if key not in set(a.obs[groupby].dropna())]
    if unknown_keys:
        raise ValueError(f'mapping keys are not observed in {groupby!r}: {unknown_keys!r}')
    for value in a.obs[groupby]:
        missing = pd.isna(value)
        in_mapping = not missing and value in labels
        if missing and unmapped == 'error':
            raise ValueError('missing group label with unmapped=error')
        if not missing and not isinstance(value, str):
            raise ValueError(f'{groupby!r} must contain string labels or NA (numeric labels are not inferred)')
        if not missing and isinstance(value, str) and not value.strip():
            raise ValueError(f'{groupby!r} contains blank labels')
        if in_mapping:
            label = labels[value]
            uncertain = False
        elif unmapped == 'uncertain':
            label = uncertain_label
            uncertain = True
        elif unmapped == 'na':
            label = pd.NA
            uncertain = False
        elif unmapped == 'keep':
            label = pd.NA if missing else value
            uncertain = False
        else:
            raise ValueError(f'unmapped group label {value!r} with unmapped=error')
        values.append(label)
        key = _group_value(value)
        if key not in seen:
            seen.add(key)
            rows.append(dict(group=key, label=label, evidence=evidence_map.get(key, pd.NA),
                             uncertain=uncertain, n_cells=int((a.obs[groupby] == value).sum())
                             if not missing else int(a.obs[groupby].isna().sum())))
    table = pd.DataFrame(rows, columns=['group', 'label', 'evidence', 'uncertain', 'n_cells'])
    # Categorical strings preserve real NA and are directly h5ad serializable.
    for name in ('group', 'label', 'evidence'):
        table[name] = pd.Categorical(table[name])
    record = dict(column=column, groupby=groupby, original_cluster_column=groupby,
                  unmapped=unmapped, uncertain_label=uncertain_label,
                  n_cells=int(a.n_obs),
                  n_uncertain=int(sum(row['n_cells'] for row in rows if row['uncertain'])),
                  mapping_table=table,
                  evidence_available=int(table['evidence'].notna().sum()),
                  source='user_declared_manual')
    frame = pd.DataFrame({'obs_id': a.obs_names, column: values})
    target = set_metadata(a, frame, columns=[column], overwrite=overwrite, inplace=inplace)
    if inplace:
        result = a
    else:
        result = target
        # Native AnnData copies retain Python objects inside pandas uns cells.
        from sctidy.core._adata_utils import _copy_uns
        result.uns = _copy_uns(result.uns)
    new_records = dict(_registry.section(result, _registry.MANUAL_ANNOTATION, strict=True))
    new_records[column] = record
    _registry.set_field(result, _registry.MANUAL_ANNOTATION, new_records, on_malformed='raise')
    if inplace:
        return data
    return sctidy_object(result, validate=False) if wrapper else result


@single_threaded
def summarize_celltype_qc(data, *, sample_column=None, cell_type_column=None,
                          qc_flag_column='qc_flag', qc_review_column='qc_review',
                          qc_missing_column='qc_missing',
                          doublet_column='scrublet_class', missing='error'):
    """Sample × cell-type QC/doublet support counts; never removes cells.

    Unavailable QC or doublet columns produce nullable NA counts, not fabricated
    zeros. ``missing`` controls missing sample/cell-type labels only.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    sample_column : default None
        ``obs`` column with sample labels. ``None`` uses the default sample column
        (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
        else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in ``obs``;
        it raises when there is none or several.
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
    >>> from sctidy.annotation.manual_labels import summarize_celltype_qc
    >>> qc_summary = summarize_celltype_qc(adata, sample_column='sample', cell_type_column='celltype')
    """
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(data, sample_column, caller='summarize_celltype_qc')
    cell_type_column = resolve_groupby(data, cell_type_column, name='cell_type_column',
                                       caller='summarize_celltype_qc')
    from sctidy.core.tidy_object import sctidy_object
    if not isinstance(missing, str) or missing not in ('error', 'exclude'):
        raise ValueError("missing must be 'error' or 'exclude'")
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    _validate(a)
    for key in (sample_column, cell_type_column):
        if not isinstance(key, str) or key not in a.obs:
            raise ValueError(f'unknown column {key!r}')
    _strings(a.obs[sample_column], sample_column, allow_na=missing == 'exclude')
    _strings(a.obs[cell_type_column], cell_type_column, allow_na=missing == 'exclude')
    booleans = [c for c in (qc_flag_column, qc_review_column, qc_missing_column) if c in a.obs]
    for column in booleans:
        if not pd.api.types.is_bool_dtype(a.obs[column].dtype) or a.obs[column].isna().any():
            raise ValueError(f'{column!r} must be a nonmissing bool column')
    doublet_available = doublet_column in a.obs
    if doublet_available:
        values = set(a.obs[doublet_column].dropna().unique())
        if not values.issubset({'singlet', 'doublet'}):
            raise ValueError(f'{doublet_column!r} must contain singlet/doublet or NA')
    if not booleans and not doublet_available:
        raise ValueError('no QC or doublet columns available for a support summary')
    rows = []
    for (sample, celltype), part in a.obs.groupby([sample_column, cell_type_column],
                                                  observed=True, sort=False):
        n = len(part)
        row = dict(sample_id=sample, cell_type=celltype, n_cells=n)
        if qc_flag_column in part:
            fail = part[qc_flag_column].to_numpy(dtype=bool)
            row['n_qc_fail'] = int(fail.sum())
            row['pct_qc_fail'] = 100. * int(fail.sum()) / n
        else:
            row['n_qc_fail'] = pd.NA
            row['pct_qc_fail'] = pd.NA
        if qc_review_column in part:
            review = part[qc_review_column].to_numpy(dtype=bool)
            row['n_qc_review'] = int(review.sum())
            row['pct_qc_review'] = 100. * int(review.sum()) / n
        else:
            row['n_qc_review'] = pd.NA
            row['pct_qc_review'] = pd.NA
        if qc_missing_column in part:
            miss = part[qc_missing_column].to_numpy(dtype=bool)
            row['n_qc_missing'] = int(miss.sum())
            row['pct_qc_missing'] = 100. * int(miss.sum()) / n
        else:
            row['n_qc_missing'] = pd.NA
            row['pct_qc_missing'] = pd.NA
        if doublet_available:
            values_ = part[doublet_column]
            row['n_doublet'] = int(values_.eq('doublet').sum())
            row['pct_doublet'] = 100. * int(values_.eq('doublet').sum()) / n
            row['n_unassessed'] = int(values_.isna().sum())
            row['pct_unassessed'] = 100. * int(values_.isna().sum()) / n
        else:
            row['n_doublet'] = pd.NA
            row['pct_doublet'] = pd.NA
            row['n_unassessed'] = pd.NA
            row['pct_unassessed'] = pd.NA
        rows.append(row)
    columns = ['sample_id', 'cell_type', 'n_cells',
               'n_qc_fail', 'pct_qc_fail', 'n_qc_review', 'pct_qc_review',
               'n_qc_missing', 'pct_qc_missing',
               'n_doublet', 'pct_doublet', 'n_unassessed', 'pct_unassessed']
    result = pd.DataFrame(rows, columns=columns)
    for column in ('n_qc_fail', 'n_qc_review', 'n_qc_missing', 'n_doublet', 'n_unassessed'):
        result[column] = pd.array(result[column], dtype='Int64')
    for column in ('pct_qc_fail', 'pct_qc_review', 'pct_qc_missing', 'pct_doublet', 'pct_unassessed'):
        result[column] = pd.array(result[column], dtype='Float64')
    result.attrs.update(sample_column=sample_column, cell_type_column=cell_type_column,
                        descriptive_only=True,
                        note='Cells are counted within observed sample × cell-type groups; no cluster is removed.')
    return result
