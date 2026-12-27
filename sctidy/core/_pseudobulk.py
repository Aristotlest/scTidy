"""Pseudobulk aggregation of counts by sample and group (private).

Shared by the public ``stats.sample_analysis.aggregate_pseudobulk`` and the annotation
reference builders (``reference_similarity``, ``state_reference``), which need the same
sum-by-group counts on the core layer.
"""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._utils.checks import _column, _strings
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._adata_utils import _counts
from sctidy.core._idents import resolve_groupby
from sctidy.core._sources import COUNTS, resolve_source
from sctidy.core._species import recorded_species
from sctidy.core.single_cell import _validate, _ids, _input_table
from sctidy.core import _registry

_RESERVED = {'group', 'n_cells', 'n_total', 'n_labeled', 'n_missing',
             'denominator_n', 'proportion', 'included', 'pseudobulk_id'}


def _levels(series, observed=False):
    if isinstance(series.dtype, pd.CategoricalDtype):
        if observed:
            series = series.cat.remove_unused_categories()
        return series.cat.categories.tolist()
    return list(pd.unique(series.dropna()))


def _support(adata, sample_key, groupby, samples, groups, missing):
    _validate(adata)
    if missing not in ('error', 'drop'):
        raise ValueError("missing must be 'error' or 'drop' (groupby only)")
    sample = _column(adata.obs, sample_key)
    group = _column(adata.obs, groupby)
    _strings(sample, sample_key)
    _strings(group, groupby, allow_na=missing == 'drop')
    if samples is None:
        frame = pd.DataFrame({'sample_id': pd.unique(sample)})
    else:
        frame = _input_table(samples).reset_index(drop=True)
        _ids(_column(frame, 'sample_id'), 'sample_id')
        if set(frame.columns) & _RESERVED:
            raise ValueError('sample covariates collide with reserved output columns')
        if not sample.isin(frame.sample_id).all():
            raise ValueError('samples table must cover every obs sample; unknown obs samples')
    known = _levels(group)
    selected = known if groups is None else _ids(groups, 'groups').tolist()
    if groups is not None and not set(selected).issubset(known):
        raise ValueError('unknown groups; only observed or categorical declared groups are selectable')
    ns, ng = len(frame), len(selected)
    si = pd.Index(frame.sample_id).get_indexer(sample)
    gi = pd.Index(selected).get_indexer(group)
    total = np.bincount(si, minlength=ns).astype(np.int64)
    labeled = np.bincount(si[group.notna().to_numpy()], minlength=ns).astype(np.int64)
    valid = gi >= 0
    positions = np.flatnonzero(valid)
    support_rows = si[positions] * ng + gi[positions]
    cells = np.bincount(support_rows, minlength=ns * ng).astype(np.int64)
    support = _copy_metadata(frame.iloc[np.repeat(np.arange(ns), ng)].reset_index(drop=True))
    group_values = np.tile(np.asarray(selected, dtype=object), ns)
    if isinstance(group.dtype, pd.CategoricalDtype):
        support['group'] = pd.Categorical(group_values, categories=known, ordered=group.cat.ordered)
    else:
        support['group'] = group_values
    support['n_cells'] = cells
    for name, values in [('n_total', total), ('n_labeled', labeled), ('n_missing', total - labeled)]:
        support[name] = np.repeat(values, ng)
    return support, positions, support_rows


def _aggregate_pseudobulk(data, *, sample_column, groupby=None, source=None, samples=None,
                          groups=None, min_cells=1, missing='error', caller='aggregate_pseudobulk'):
    """Sum declared counts into CSR int64 X by sample x group (plain AnnData in and out)."""
    groupby = resolve_groupby(data, groupby, caller=caller)
    if isinstance(min_cells, (bool, np.bool_)) or not isinstance(min_cells, (int, np.integer)) or min_cells < 1:
        raise ValueError('min_cells must be a positive non-bool integer')
    source = resolve_source(data, source, COUNTS)
    support, positions, support_rows = _support(data, sample_column, groupby, samples, groups, missing)
    # Sparse multiplication allocates the output. Never modify the input CSR.
    counts, var = _counts(data, source, copy=False)
    included = support.n_cells.to_numpy() >= min_cells
    if not included.any():
        raise ValueError('no sample-group combinations meet min_cells')
    support['included'] = included
    ids = [f'pb{i + 1:06d}' for i in range(int(included.sum()))]
    audit_ids = np.full(len(support), None, dtype=object)
    audit_ids[included] = ids
    support['pseudobulk_id'] = pd.Categorical(audit_ids, categories=ids)
    mapping = np.full(len(support), -1, dtype=np.int64)
    mapping[included] = np.arange(len(ids))
    rows = mapping[support_rows]
    keep = rows >= 0
    indicator = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.int64),
                                   (rows[keep], positions[keep])), shape=(len(ids), data.n_obs))
    obs = _copy_metadata(support.loc[included].drop(columns=['included', 'pseudobulk_id']).reset_index(drop=True))
    obs.index = pd.Index(ids)
    pb = ad.AnnData(X=(indicator @ counts).tocsr(), obs=obs, var=var)
    # X is registered as counts so source=None finds it downstream (run_pseudobulk_de).
    _registry.update_root(pb, {
        'data_type': 'bulk', 'value_type': 'counts',
        _registry.SOURCES: {'X': {'kind': 'counts'}},
        _registry.PSEUDOBULK: {
            'source': source, 'sample_column': sample_column, 'groupby': groupby,
            'min_cells': int(min_cells), 'missing': missing, 'support': support,
        },
    })
    # The species travels with the data, so DE tables of the pseudobulk object record it.
    species = recorded_species(data)
    if species is not None:
        _registry.set_field(pb, _registry.SPECIES, species)
    return pb
