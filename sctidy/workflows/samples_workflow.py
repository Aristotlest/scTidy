"""Sample integration and clustering wrappers (Seurat or Scanpy route) over existing scTidy steps.

``run_samples_integration`` with ``route='seurat'`` mirrors the R helper
``run_seurat_integration`` of the user's R scripts (``run_seurat_integration.R``,
Seurat 6.0.1: merge, LogNormalize, split-layer VST features, optional cell-cycle
scoring, ScaleData with regression, PCA, HarmonyIntegration); ``route='scanpy'``
uses Scanpy normalisation, dispersion HVG and scaling instead. ``run_samples_clustering`` runs
the clustering step: ``route='seurat'`` mirrors ``run_seurat_clustering.R``
(FindNeighbors, FindClusters over a resolution grid, RunUMAP) and
``route='scanpy'`` runs ``sc_clustering._run_clustering`` (scanpy neighbours,
Leiden, UMAP). Both only compose existing public scTidy functions with fixed
arguments; no step is reimplemented. The R script's optional scDblFinder step is
not part of the workflow: remove doublets first with ``remove_doublets_scdblfinder``.
See docs/SAMPLE_INTEGRATION_WORKFLOW.md.
"""
from collections.abc import Mapping, Sequence
import inspect
import numbers
import re

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core import _registry, _workflow
from sctidy.core._threads import single_threaded
from sctidy.core._sources import COUNTS, registered_kind, resolve_source
from sctidy.core._idents import active_ident, identity_values, record_idents
from sctidy.core._library import (READER_COLUMN, record_library_column, recorded_library_column,
                                   shared_library_column)
from sctidy.core._artifacts import prune_artifact_records, record_default_reduction
from sctidy.core._species import (check_species, ensembl_species, mitochondrial_pattern,
                                  record_species, recorded_species, resolve_species, samples_species)
from sctidy.core._adata_utils import _copy_uns
from sctidy.core.single_cell import _detach_target_metadata, _shared_copy, _writable
from sctidy._utils.tidy_table import _copy_metadata
from sctidy._utils.checks import _warn_user as _warn
from sctidy.core._boundary import sctidy_io
from sctidy._utils.typing import Data
from sctidy.core._idents import resolve_groupby

__all__ = ['set_workflow', 'get_workflow', 'set_species', 'get_species', 'set_idents', 'get_idents', 'run_samples_integration', 'run_samples_clustering', 'rerun_umap']

_SEED_MAX = 2 ** 31 - 1           # harmony_r and find_clusters(route='seurat') accept signed 32-bit seeds
_LOGNORM, _SCALED, _HARMONY = 'lognorm', 'scaled', 'X_pca_harmony'
#: Arguments of the former in-workflow doublet step (removed 2026-12-07): rejected with a pointer.
_REMOVED_DOUBLET_ARGUMENTS = ('run_doublet_detection', 'min_cells_for_doublet', 'scdblfinder_arguments')


def _flag(value, name):
    if type(value) is not bool:
        raise TypeError(f'{name} must be Python bool')
    return value


def _int(value, name, minimum, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum \
            or (maximum is not None and value > maximum):
        bound = f' and <= {maximum}' if maximum is not None else ''
        raise ValueError(f'{name} must be an integer >= {minimum}{bound}')
    return int(value)


def _real(value, name, positive=True):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) \
            or (value <= 0 if positive else value < 0):
        raise ValueError(f'{name} must be a finite {"positive" if positive else "nonnegative"} real number')
    return float(value)


def _name(value, name):
    if not isinstance(value, str) or not value.strip() or any(c.isspace() for c in value) or '/' in value:
        raise ValueError(f'{name} must be a nonblank string without whitespace or slash')
    return value


def _strings(value, name, allow_empty=True):
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if isinstance(value, (bytes, Mapping)) or not isinstance(value, Sequence) and not hasattr(value, '__iter__'):
        raise ValueError(f'{name} must be a string or a sequence of strings')
    items = list(value)
    if any(not isinstance(v, str) or not v.strip() for v in items):
        raise ValueError(f'{name} must contain nonblank strings')
    if not items and not allow_empty:
        raise ValueError(f'{name} must not be empty')
    return items


def _private_copy(adata):
    target = adata.copy()
    _detach_target_metadata(target)
    target.obs = _copy_metadata(adata.obs)
    target.uns = _copy_uns(adata.uns)
    return target


def _unique_spatial_libraries(names, parts):
    """Renames an ``uns['spatial']`` library that repeats one of an earlier sample.

    Slides read with the same library ID (scanpy's default 'spatial', or one Space Ranger
    ``--id``) are merged under the sample name. Update the recorded obs column
    or the reader's original column for older inputs without a record.
    """
    seen = set()
    for name, part in zip(names, parts):
        libraries = part.uns.get('spatial')
        if not isinstance(libraries, Mapping):
            continue
        renamed = {}
        for library in libraries:
            new = library
            if new in seen:
                new, suffix = name, 1
                while new in seen or new in libraries:
                    new, suffix = f'{name}_{suffix}', suffix + 1
                renamed[library] = new
            seen.add(new)
        if not renamed:
            continue
        part.uns['spatial'] = {renamed.get(k, k): v for k, v in libraries.items()}
        key = recorded_library_column(part) or READER_COLUMN
        if key in part.obs:
            column = part.obs[key]
            part.obs[key] = column.astype(object).map(lambda v: renamed.get(v, v)).astype(
                'category' if isinstance(column.dtype, pd.CategoricalDtype) else object)
        _warn(f"Sample {name}: uns['spatial'] library "
              + ', '.join(f'{old!r} -> {new!r}' for old, new in renamed.items())
              + ' renamed; an earlier sample uses the same library ID.')


def _merge_samples(samples, batch_column, *, source=None):
    """Concatenate a {sample_id: AnnData} mapping like Seurat merge(add.cell.ids=names)."""
    from sctidy.core.tidy_object import sctidy_object
    if not samples:
        raise ValueError('data mapping must contain at least one sample')
    names = list(samples)
    if any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError('sample IDs (mapping keys) must be nonblank strings')
    parts = []
    for name in names:
        value = samples[name]
        value = value.adata if isinstance(value, sctidy_object) else value
        if not isinstance(value, ad.AnnData):
            raise TypeError('mapping values must be AnnData or sctidy_object')
        if value.isbacked:
            raise ValueError('backed input unsupported; call .to_memory() explicitly')
        if value.n_obs == 0:
            raise ValueError(f'sample {name!r} has no cells')
        if isinstance(source, str) and source.startswith('layer:') and source[6:] not in value.layers:
            raise ValueError(f'sample {name!r} is missing the requested source {source!r}')
        part = _private_copy(value)
        if batch_column in part.obs:
            old = pd.unique(part.obs[batch_column].astype(str))
            if list(old) != [name]:
                _warn(f'Sample {name}: overwriting existing obs column {batch_column!r} with the mapping key.')
        part.obs[batch_column] = name
        if len(names) > 1:                       # Seurat merge(add.cell.ids = sample names)
            part.obs_names = [f'{name}_{cell}' for cell in part.obs_names]
        parts.append(part)
    for name, part in zip(names, parts):
        if not part.var_names.is_unique:
            raise ValueError(f'sample {name!r} has duplicated var_names')
    # Seurat merge: the union of the samples' features (first sample's order, then the
    # features new in each later sample), with zero counts where a sample lacks a feature
    # (e.g. after per-sample min.cells filtering in CreateSeuratObject / load_samples).
    features = parts[0].var_names
    for part in parts[1:]:
        if not part.var_names.equals(features):
            features = features.append(part.var_names[~part.var_names.isin(features)])
    if len(parts) > 1:
        _unique_spatial_libraries(names, parts)
    if len(parts) == 1:
        merged = parts[0]
    else:
        # An absent layer is unknown for the whole sample. Only missing genes
        # within shared layers have the zero-count meaning of a Seurat merge.
        shared = set.intersection(*(set(part.layers) for part in parts))
        omitted = set()
        for part in parts:
            for key in set(part.layers) - shared:
                omitted.add(key)
                del part.layers[key]
        if omitted:
            _warn(f'Omitting layers missing from some samples: {sorted(omitted)}')
        var = pd.concat([_copy_metadata(p.var) for p in parts], axis=0)
        first = var[~var.index.duplicated(keep='first')].reindex(features)
        if 'gene_ids' in var:
            ids = var['gene_ids'].dropna()
            ids = ids[ids.astype(str).str.strip().ne('')]
            distinct = ids.groupby(level=0, sort=False).nunique()
            conflicts = distinct.index[distinct > 1]
            if len(conflicts):
                raise ValueError(f'conflicting gene_ids for shared var_names: {conflicts[:10].tolist()}')
            first['gene_ids'] = ids[~ids.index.duplicated()].reindex(features)
        merged = ad.concat(parts, axis=0, join='outer', merge='same', fill_value=0)
        merged = merged[:, features].copy()
        merged.var = first
        # concat drops uns; keep each sample's scTidy records (import, QC, ambient RNA, ...).
        records = {}
        for name, part in zip(names, parts):
            record = _registry.root(part)
            if record:
                records[name] = _copy_uns(record)
        if records:
            _registry.update_root(merged, {_registry.SAMPLES: records})
        # Spatial libraries (scale factors, images, coordinate metadata) are keyed by
        # library_id, as squidpy/scanpy expect after concatenating slides.
        spatial = {}
        for name, part in zip(names, parts):
            libraries = part.uns.get('spatial')
            if not isinstance(libraries, Mapping):
                continue
            spatial.update(libraries)        # unique across samples (_unique_spatial_libraries)
        if spatial:
            merged.uns['spatial'] = spatial
        workflow = _shared_workflow(dict(zip(names, parts)))
        if workflow is not None:   # the samples' workflow carries over to the merged object
            _registry.set_field(merged, _registry.DEFAULTS, {'workflow': workflow})
        species = samples_species(dict(zip(names, parts)), caller='merging samples')
        if species is not None:    # so is the samples' common species
            record_species(merged, species)
        library_column = shared_library_column(parts)
        if library_column is not None:   # and the library column all samples record
            record_library_column(merged, library_column)
    if not merged.obs_names.is_unique:
        raise ValueError('cell names are not unique after merging')
    merged.obs[batch_column] = pd.Categorical(merged.obs[batch_column].astype(str), categories=names)
    return merged


def _shared_workflow(samples):
    """Workflow stored on the samples of a mapping, None if none stores one; mixed workflows raise."""
    return _workflow.stored_workflow(samples)


def _set_workflow_on(adata, workflow):
    defaults = dict(_registry.section(adata, _registry.DEFAULTS, strict=True))
    defaults['workflow'] = workflow
    _registry.set_field(adata, _registry.DEFAULTS, defaults, on_malformed='raise')


@single_threaded
def set_workflow(data: Data, workflow, *, inplace=False) -> Data:
    """Choose the analysis workflow that routed functions follow when their route arguments are None.

    The workflow is stored in ``uns['sctidy']['defaults']['workflow']``. Routed
    functions (``normalize_log1p``, ``select_highly_variable``, ``scale_data``, ``run_pca``,
    ``build_neighbors``, ``find_clusters``, ``find_all_markers``, ``find_subclusters``,
    ``run_samples_integration``, ``run_samples_clustering``) read it for every route argument left ``None``;
    an argument passed explicitly always wins, and an object without a workflow
    uses ``'sctidy'``.

    * ``'sctidy'``: the Seurat route; clustering with Seurat Leiden on the
      weighted SNN graph (``cluster_method='leiden'``, ``leiden_method='igraph'``).
      Leiden guarantees connected clusters (Traag et al. 2019), and the igraph
      Leiden keeps the SNN edge weights.
    * ``'seurat_default'``: the Seurat route with Seurat's own ``FindClusters``
      defaults (Louvain, algorithm 1; ``'leiden'`` runs with ``'leidenbase'``).
    * ``'scanpy_default'``: the Scanpy route (``route='scanpy'``;
      clustering with igraph Leiden).

    A mapping of samples (``load_samples`` output) gets the workflow on every
    sample; ``run_samples_integration`` carries it to the merged object. History
    records the workflow and the values it filled in, and ``methods_text``
    reports them.

    Parameters
    ----------
    data : required
        AnnData, sctidy_object, or a mapping of sample IDs to AnnData/sctidy_object.
    workflow : required
        ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.
    inplace : default False
        Bool; write into ``data`` (every sample of a mapping) and return it.

    Returns
    -------
    Object of the input type with the workflow recorded (a mapping of copies unless
    ``inplace=True``).

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import set_workflow
    >>> adata = set_workflow(adata, 'seurat_default')
    """
    from sctidy.core.tidy_object import sctidy_object
    _workflow.check_workflow(workflow)
    _flag(inplace, 'inplace')
    if isinstance(data, Mapping):
        if not data:
            raise ValueError('data mapping must contain at least one sample')
        values = {}
        for name, value in data.items():
            if not isinstance(getattr(value, 'adata', value), ad.AnnData):
                raise TypeError('mapping values must be AnnData or sctidy_object')
            values[name] = set_workflow(value, workflow, inplace=inplace)
        if inplace:
            return data
        result = type(data)() if isinstance(data, dict) else {}
        result.update(values)
        return result
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be AnnData, sctidy_object or a mapping of them')
    _writable(adata, not inplace)
    if inplace:
        _set_workflow_on(adata, workflow)
        return data
    target = _shared_copy(adata)        # writes uns only; matrices shared read-only
    _set_workflow_on(target, workflow)
    return sctidy_object(target, validate=False) if wrapped else target


def get_workflow(data):
    """Active workflow of ``data``: the one set with ``set_workflow``, else ``'sctidy'``.

    Parameters
    ----------
    data : required
        AnnData, sctidy_object, or a mapping of sample IDs to them (all samples must share one
        workflow).

    Returns
    -------
    ``str``: ``'sctidy'``, ``'seurat_default'`` or ``'scanpy_default'``.

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import get_workflow
    >>> get_workflow(adata)
    """
    if isinstance(data, Mapping):
        shared = _shared_workflow(data)
        return _workflow.DEFAULT_WORKFLOW if shared is None else shared
    if not isinstance(getattr(data, 'adata', data), ad.AnnData):
        raise TypeError('data must be AnnData, sctidy_object or a mapping of them')
    return _workflow.workflow_of(data)


@single_threaded
def set_species(data: Data, species, *, inplace=False) -> Data:
    """Record the species of the data, read by every function with a species-dependent rule.

    The species is stored in ``uns['sctidy']['species']``. ``load_samples``
    records it on every sample (from ``species=`` or the Ensembl gene IDs) and
    ``read_sc_object`` when it can; call ``set_species`` for other objects, or to
    correct a record. Functions that need the species (QC gene patterns of
    ``add_qc_metrics`` and ``run_samples_integration``, cell-cycle gene lists,
    sex genes, gene-ID conversion, cell-communication resources, ...) use an
    explicit ``species=`` argument, else this record, else the Ensembl gene-ID
    prefixes (``ENSG`` human, ``ENSMUSG`` mouse), and raise when none gives it;
    an explicit argument that contradicts the record raises. The record is kept
    by subsetting and saving, and ``run_samples_integration`` carries it to the
    merged object when all samples agree.

    Parameters
    ----------
    data : required
        AnnData, sctidy_object, or a mapping of sample IDs to AnnData/sctidy_object.
    species : required
        ``'human'`` or ``'mouse'``; Ensembl gene IDs of the other species raise.
    inplace : default False
        Bool; write into ``data`` (every sample of a mapping) and return it.

    Returns
    -------
    Object of the input type with the species recorded (a mapping of copies unless
    ``inplace=True``).

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import set_species
    >>> adata = set_species(adata, 'mouse')
    """
    from sctidy.core.tidy_object import sctidy_object
    species = check_species(species)
    _flag(inplace, 'inplace')
    if isinstance(data, Mapping):
        if not data:
            raise ValueError('data mapping must contain at least one sample')
        values = {}
        for name, value in data.items():
            if not isinstance(getattr(value, 'adata', value), ad.AnnData):
                raise TypeError('mapping values must be AnnData or sctidy_object')
            values[name] = set_species(value, species, inplace=inplace)
        if inplace:
            return data
        result = type(data)() if isinstance(data, dict) else {}
        result.update(values)
        return result
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be AnnData, sctidy_object or a mapping of them')
    inferred = ensembl_species(adata, caller='set_species')
    if inferred is not None and inferred != species:
        raise ValueError(f'set_species: species={species!r}, but the Ensembl gene IDs are {inferred}')
    _writable(adata, not inplace)
    if inplace:
        record_species(adata, species)
        return data
    target = _shared_copy(adata)        # writes uns only; matrices shared read-only
    record_species(target, species)
    return sctidy_object(target, validate=False) if wrapped else target


def get_species(data):
    """Species recorded on ``data`` with ``set_species`` (or by ``load_samples``), else None.

    Only the record is read; Ensembl gene IDs are not inspected.

    Parameters
    ----------
    data : required
        AnnData, sctidy_object, or a mapping of sample IDs to them (samples with different species
        raise; ``None`` unless every sample has the species recorded).

    Returns
    -------
    ``'human'``, ``'mouse'`` or ``None``.

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import get_species
    >>> get_species(adata)
    """
    if isinstance(data, Mapping):
        found = {name: get_species(value) for name, value in data.items()}
        distinct = sorted({v for v in found.values() if v is not None})
        if len(distinct) > 1:
            raise ValueError(f'the samples have different species: {found}')
        return distinct[0] if distinct and None not in found.values() else None
    if not isinstance(getattr(data, 'adata', data), ad.AnnData):
        raise TypeError('data must be AnnData, sctidy_object or a mapping of them')
    return recorded_species(data)


@single_threaded
def set_idents(data: Data, column, *, levels=None, ordered=None, inplace=False) -> Data:
    """Make an obs column the active identity read by grouping parameters left ``None``.

    The column is stored as categorical and recorded in
    ``uns['sctidy']['defaults']['idents']`` (Seurat ``Idents<-``). Functions that
    group the cells of the object by identity (``groupby`` or ``cell_type_column``
    left ``None``) use this column. ``find_clusters`` and ``run_samples_clustering``
    set it, and ``read_sc_object`` records the Seurat ``Idents``. Plain numeric
    labels must be converted to strings explicitly; existing numeric categorical
    levels are kept when ``levels`` is omitted. Explicit levels must be a sequence
    of nonempty string labels.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    column : required
        Existing categorical (or string) obs column to register as the active identity.
    levels : default None
        Sequence of unique, nonempty string categories giving the level order; ``None`` keeps
        existing categorical levels.
    ordered : default None
        Bool or ``None``; whether the categorical is ordered (``None`` keeps the current setting).
    inplace : default False
        Bool; write into ``data`` and return it.

    Returns
    -------
    Object of the input type with the identity registered (``data`` when ``inplace=True``).

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import set_idents
    >>> adata = set_idents(adata, 'celltype')
    """
    from sctidy.core.tidy_object import sctidy_object
    _flag(inplace, 'inplace')
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    values = identity_values(adata.obs, column, levels=levels, ordered=ordered)
    _writable(adata, not inplace)
    if inplace:
        record_idents(adata, column, values)
        return data
    target = _shared_copy(adata)        # writes obs and uns only; matrices shared read-only
    target.obs = _copy_metadata(target.obs)
    target.var = _copy_metadata(target.var)
    record_idents(target, column, values)
    return sctidy_object(target) if wrapped else target


def get_idents(data):
    """Active identity column recorded with ``set_idents`` (or by clustering), else None.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.

    Returns
    -------
    ``str`` obs column name, or ``None`` when no active identity is recorded or the recorded column
    is not in ``obs``.

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import get_idents
    >>> get_idents(adata)
    """
    if not isinstance(getattr(data, 'adata', data), ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    return active_ident(data)


def _batch_levels(adata, batch_column):
    if not isinstance(batch_column, str) or batch_column not in adata.obs:
        raise ValueError(f'batch_column {batch_column!r} not found in obs')
    values = adata.obs[batch_column]
    if values.isna().any():
        raise ValueError(f'batch_column {batch_column!r} contains missing values')
    if any(not isinstance(v, str) or not v.strip() for v in values.astype(object)):
        raise ValueError(f'batch_column {batch_column!r} must contain nonblank strings')
    return list(pd.unique(values.astype(object)))


def _percentage_feature_set(adata, source, pattern):
    """Seurat PercentageFeatureSet(pattern=): 100 * matched counts / total counts (NaN at total 0)."""
    from sctidy.core._adata_utils import _counts
    counts, var = _counts(adata, source)
    mask = np.array([bool(re.search(pattern, gene)) for gene in var.index])
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    numerator = np.asarray(counts[:, mask].sum(axis=1)).ravel().astype(float)
    value = np.full(adata.n_obs, np.nan)
    np.divide(100. * numerator, totals, out=value, where=totals != 0)
    return value


def _commit(data, adata, candidate, wrapped):
    """Install ``candidate`` into the input (inplace=True) without touching X."""
    if wrapped:
        data._adata = candidate
        return data
    if candidate.n_obs != adata.n_obs or not candidate.obs_names.equals(adata.obs_names):
        keep = adata.obs_names.isin(candidate.obs_names)
        adata._inplace_subset_obs(keep)
    adata.obs = candidate.obs
    adata.var = candidate.var
    for axis in ('layers', 'obsm', 'varm', 'obsp'):
        store = getattr(adata, axis)
        for key, value in getattr(candidate, axis).items():
            store[key] = value
    adata.uns = candidate.uns
    return data


def _record(candidate, name, config):
    workflows = dict(_registry.section(candidate, _registry.WORKFLOWS, strict=True))
    workflows[name] = config
    _registry.set_field(candidate, _registry.WORKFLOWS, workflows, on_malformed='raise')


@sctidy_io(wrap='input')
@single_threaded
def run_samples_integration(data, *, source=None, route=None, batch_column='sample_id',
                            n_top_genes=2000, exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None, g2m_genes=None,
                            vars_to_regress=None,
                            harmony_lambda=1., random_seed=42, max_dense_bytes=20_000_000_000,
                            overwrite=False, inplace=False, **removed):
    """Merge, normalisation, HVG, scaling, PCA and Harmony of samples in one call.

    ``route='seurat'`` (the Seurat route, default) mirrors ``run_seurat_integration``
    of the R script ``run_seurat_integration.R`` (Seurat 6.0.1: merge, split layers,
    LogNormalize, vst, ScaleData, PCA, ``IntegrateLayers(HarmonyIntegration)``) by
    composing existing scTidy functions with fixed arguments (the Python name
    ``run_seurat_integration`` is the Seurat IntegrateLayers CCA/RPCA port).
    ``route='scanpy'`` (the Scanpy route) runs the Scanpy defaults for steps 3, 4
    and 6 (see below) and shares the other steps. ``None`` follows the workflow
    (``set_workflow``; for a mapping, the workflow its samples share):
    ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.

    1. ``data`` mapping: samples are concatenated (Seurat ``merge``; cell names
       become ``<sample>_<cell>`` when there is more than one sample; the genes
       are the union over samples, first sample's order then the genes new in
       each later sample, with zero counts where a sample lacks a gene), the
       mapping key is written to ``batch_column`` and each sample's
       ``uns['sctidy']`` records (import, QC, ambient RNA, ...) are kept under
       ``uns['sctidy']['samples'][sample_id]``. One AnnData/sctidy_object may
       already hold one or more batches in ``batch_column``. Doublets are not
       removed here: pass samples already cleaned by ``remove_doublets_scdblfinder``
       (the R script's in-workflow scDblFinder step is a separate call).
    2. ``pct_mt`` when absent: Seurat ``PercentageFeatureSet`` with the
       mitochondrial pattern of the object's species (``^MT-`` human, ``^mt-``
       mouse; see ``set_species``) on ``source`` (Python ``re.search``; 100 x
       matched / total counts, NaN for zero totals). An existing column, e.g.
       from ``load_samples``, is kept.
    3. ``normalize_log1p(route=flavor)`` into ``layers['lognorm']`` (Seurat
       LogNormalize, or Scanpy ``normalize_total`` + ``log1p``; 10,000 per cell).
    4. ``select_highly_variable(route=flavor, n_top_genes=
       n_top_genes)``: Seurat vst on ``source``, or Scanpy's
       dispersion rule on ``layer:lognorm``; with more than one batch
       ``batch_column`` and ``batch_combine=flavor`` (Seurat split-layer
       consensus, or Scanpy's per-batch rule). ``exclude_genes`` present in
       ``var_names`` are then unmarked, and with ``exclude_sex_genes`` also the
       built-in chrY and X-inactivation genes of ``sctidy.sex_genes`` (names and
       Ensembl IDs). Unmarked genes are not replaced, so fewer than
       ``n_top_genes`` features remain, as in the R script.
    5. ``run_cell_cycle=True``: ``score_cell_cycle`` on ``layer:lognorm`` (split
       by ``batch_column`` when there are several batches) with the gene lists
       intersected with ``var_names`` (default lists for the object's species);
       fewer than 5 matched S or G2M genes warn and skip it, as in R. ``S_Score``/``G2M_Score`` are appended to the
       regression variables (Seurat route only).
    6. Regression variables missing from ``obs`` warn and are dropped;
       ``scale_data(route=flavor, mask_var='highly_variable', max_value=10)``
       into ``layers['scaled']`` (Seurat ScaleData with regression, or Scanpy
       ``scale`` without regression).
    7. ``run_pca`` on ``layer:scaled`` with ``n_comps=min(50, n_cells - 1, n_hvg
       - 1)``.
    8. More than one batch: ``run_harmony(backend='harmony_r')`` with Seurat
       ``HarmonyIntegration`` settings (``max_iter_kmeans=20``,
       ``epsilon_cluster=1e-5``, ``epsilon_harmony=1e-2``) and
       ``lamb=harmony_lambda`` into ``obsm['X_pca_harmony']``. One batch: a
       warning, and ``X_pca_harmony`` is a copy of ``X_pca``.

    Outputs: ``obs['pct_mt']``, HVG ``var`` columns, ``layers['lognorm']`` and
    ``layers['scaled']``, PCA (``obsm['X_pca']``, ``varm['PCs']``,
    ``uns['pca']``), ``obsm['X_pca_harmony']`` and a record in
    ``uns['sctidy']['workflows']['run_samples_integration']``. Nothing is saved.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (one or more batches in ``batch_column``), or a mapping such as a
        ``sctidy_dict`` ``{sample_id: AnnData or sctidy_object}``, e.g. the output of
        ``remove_doublets_scdblfinder`` or ``run_qc_report`` (cell names become ``<sample>_<cell>``
        when there is more than one sample). Samples are merged as Seurat ``merge`` does: the genes
        are the union over samples (first sample's order, then genes new in each later sample) and
        a gene a sample lacks, e.g. after per-sample ``min_cells`` filtering in ``load_samples``,
        has zero counts there.
    source : default None
        Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) sharing the main var axis.
        ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none. For a mapping,
        each sample is resolved and all must agree.
    route : default None
        ``'seurat'`` (Seurat 6.0.1 LogNormalize, vst with the split-layer consensus, ScaleData with
        regression) or ``'scanpy'`` (Scanpy ``normalize_total`` + ``log1p``, dispersion HVG on the
        log data with Scanpy's batch rule, ``scale`` without regression). ``None`` follows the
        workflow: ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
    batch_column : default 'sample_id'
        Obs column of nonblank string batch labels (Seurat split layers and Harmony ``group.by``);
        written from the mapping keys for mapping input.
    n_top_genes : default 2000
        Integer >= 2; number of variable features (capped at ``n_vars``).
    exclude_genes : default None
        Optional gene IDs removed from the variable features; at least two must remain.
    exclude_sex_genes : default False
        Bool. ``True`` also removes the built-in sex-linked genes of ``sex_genes`` for the object's
        species (all chrY genes plus ``XIST``/``TSIX``, or ``Xist``/``Tsix`` in mouse; gene names
        and Ensembl IDs, matched to ``var_names``) from the variable features, like
        ``exclude_genes``. No match warns and excludes nothing. Use it when samples of both sexes
        are integrated.
    run_cell_cycle : default False
        Bool; ``score_cell_cycle`` on ``layer:lognorm`` (split by batch when there are several) and
        regress ``S_Score`` and ``G2M_Score``; fewer than 5 matched S or G2M genes warn and skip
        it. Seurat route only (``True`` with ``route='scanpy'`` raises).
    s_genes : default None
        S-phase genes; ``None`` uses the list of the object's species (Seurat
        ``cc.genes.updated.2019``, or its mouse orthologues ``CC_GENES_2019_MOUSE``). Give together
        with ``g2m_genes``.
    g2m_genes : default None
        G2/M-phase genes; ``None`` uses the list of the object's species (see ``s_genes``).
    vars_to_regress : default None
        Obs columns regressed out in ``scale_data``; missing columns warn and are dropped; an empty
        sequence disables regression. ``None``: ``('pct_mt',)`` on the Seurat route, none on the
        Scanpy route; columns given with ``route='scanpy'`` raise (Scanpy ``scale`` does not
        regress).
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
    ``varm['PCs']``, ``uns['pca']``), ``obsm['X_pca_harmony']`` (recorded as the default reduction,
    ``uns['sctidy']['defaults']['reduction']``) and a record in
    ``uns['sctidy']['workflows']['run_samples_integration']``; for a mapping of several samples,
    each sample's own ``uns['sctidy']`` records (import, QC, ambient RNA, ...) are kept under
    ``uns['sctidy']['samples'][sample_id]``, and the spatial library column
    (``uns['sctidy']['spatial']['library_column']``) is recorded on the merged object when every
    sample records the same one.

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import run_samples_integration
    >>> integrated = run_samples_integration(cleaned, source='layer:counts')
    """
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.pp.scanpy_workflow import normalize_log1p, scale_data, select_highly_variable
    from sctidy.pp.dimensionality import run_pca
    from sctidy.integration.harmony import run_harmony
    if removed:
        old = [k for k in removed if k in _REMOVED_DOUBLET_ARGUMENTS]
        if old:
            raise TypeError(f'run_samples_integration no longer removes doublets ({", ".join(old)} '
                            'removed); call remove_doublets_scdblfinder(samples, ...) first and pass '
                            'its result')
        if 'mitochondrial_pattern' in removed:
            raise TypeError("mitochondrial_pattern was removed; pct_mt uses the mitochondrial "
                            "pattern of the object's species (set_species(data, 'human' or 'mouse'))")
        raise TypeError('run_samples_integration() got unexpected keyword argument(s): '
                        + ', '.join(removed))
    _flag(inplace, 'inplace'); _flag(overwrite, 'overwrite'); _flag(run_cell_cycle, 'run_cell_cycle')
    _name(batch_column, 'batch_column')
    if route is not None and route not in ('seurat', 'scanpy'):
        raise ValueError("route must be 'seurat', 'scanpy' or None (the workflow's route)")
    flavor = _workflow.route(data, route)
    seed = _int(random_seed, 'random_seed', 0, _SEED_MAX)
    n_features = _int(n_top_genes, 'n_top_genes', 2)
    lamb = None if harmony_lambda is None else _real(harmony_lambda, 'harmony_lambda')
    budget = _real(max_dense_bytes, 'max_dense_bytes')
    excluded = list(_strings(exclude_genes, 'exclude_genes'))
    if not isinstance(exclude_sex_genes, bool):
        raise TypeError("exclude_sex_genes must be True or False; the species comes from the object "
                        "(set_species)")
    if vars_to_regress is None:
        vars_to_regress = _workflow.INTEGRATION_REGRESSION[flavor]
    regress = list(dict.fromkeys(_strings(vars_to_regress, 'vars_to_regress')))
    if flavor == 'scanpy' and (regress or run_cell_cycle):
        raise ValueError("vars_to_regress and run_cell_cycle need route='seurat' (Seurat "
                         "ScaleData regression); Scanpy scale does not regress")
    if (s_genes is None) != (g2m_genes is None):
        raise ValueError('give s_genes and g2m_genes together, or neither')
    if s_genes is not None:
        s_list = _strings(s_genes, 's_genes', allow_empty=False)
        g2m_list = _strings(g2m_genes, 'g2m_genes', allow_empty=False)

    mapping_input = isinstance(data, Mapping)
    if mapping_input:
        if inplace:
            raise ValueError('inplace=True is not available for mapping input')
        wrapped, adata = False, None
        if source is None:
            # Resolve before merging, while each sample still has its own registry.
            picked = {name: resolve_source(value, None, COUNTS) for name, value in data.items()}
            if len(set(picked.values())) > 1:
                raise ValueError('source=None resolves to different sources across samples ('
                                 + ', '.join(f'{k}: {v}' for k, v in picked.items())
                                 + '); pass source explicitly')
            source = next(iter(picked.values()), None)
        candidate = _merge_samples(data, batch_column, source=source)
    else:
        wrapped = isinstance(data, sctidy_object)
        adata = data.adata if wrapped else data
        if not isinstance(adata, ad.AnnData):
            raise TypeError('data must be AnnData, sctidy_object or a mapping of them')
        _writable(adata, not inplace)
        if adata.isbacked:
            raise ValueError('backed input unsupported; call .to_memory() explicitly')
        if not adata.obs_names.is_unique:
            raise ValueError('obs_names must be unique')
        _batch_levels(adata, batch_column)
        source = resolve_source(adata, source, COUNTS)
        candidate = _private_copy(adata)
    if source == 'layer:' + _SCALED:
        raise ValueError("the scaled output layer cannot overwrite the input counts source")
    levels = _batch_levels(candidate, batch_column)
    multi = len(levels) > 1
    computed_mt = 'pct_mt' not in candidate.obs
    default_cc = run_cell_cycle and s_genes is None
    # Resolved only when a species-dependent rule is used (record, else Ensembl IDs).
    species = resolve_species(None, candidate, caller='run_samples_integration',
                              required=exclude_sex_genes or computed_mt or default_cc,
                              accepts_species=False)
    sex_present, sex_species = [], species if exclude_sex_genes else None
    if exclude_sex_genes:
        # Gene names and Ensembl IDs of the built-in list, matched against var_names.
        from sctidy.core.gene_positions import sex_genes
        listed = dict.fromkeys(sex_genes(species=sex_species)
                               + sex_genes(species=sex_species, gene_key='gene_id'))
        sex_present = [g for g in listed if g in candidate.var_names]
        if not sex_present:
            _warn(f'exclude_sex_genes: none of the built-in {sex_species} sex genes is in var_names; '
                  'nothing was excluded')
        excluded = list(dict.fromkeys(excluded + sex_present))

    if computed_mt:
        candidate.obs['pct_mt'] = _percentage_feature_set(candidate, source,
                                                          mitochondrial_pattern(species))

    normalize_log1p(candidate, source=source, target_sum=10000.0, layer=_LOGNORM, route=flavor,
                    overwrite=overwrite, inplace=True)
    if mapping_input and len(data) > 1 and all(
            registered_kind(part, source) in (None, 'unknown', COUNTS) for part in data.values()):
        # Restore just the validated matrix. An explicit source can override
        # selection, but must never promote a known non-counts input to counts.
        _registry.set_field(candidate, source, {'kind': COUNTS}, section=_registry.SOURCES)
    # Seurat vst ranks counts; Scanpy's dispersion rule reads the log-normalised layer.
    select_highly_variable(candidate, source=source if flavor == 'seurat' else 'layer:' + _LOGNORM,
                           route=flavor, n_top_genes=min(n_features, candidate.n_vars),
                           batch_column=batch_column if multi else None,
                           batch_combine=flavor, overwrite=overwrite, inplace=True)
    excluded_present = []
    if excluded:
        hvg = candidate.var['highly_variable'].to_numpy(dtype=bool).copy()
        excluded_present = [g for g in dict.fromkeys(excluded) if g in candidate.var_names]
        hvg[candidate.var_names.isin(excluded_present)] = False
        if hvg.sum() < 2:
            raise ValueError('Fewer than two variable features remain after excluding genes.')
        var = _copy_metadata(candidate.var)
        var['highly_variable'] = hvg
        candidate.var = var

    cell_cycle = 'off'
    if run_cell_cycle:
        from sctidy.pp.cell_cycle import _cell_cycle_genes, score_cell_cycle
        s_all, g2m_all = _cell_cycle_genes(species) if default_cc else (s_list, g2m_list)
        s_use = [g for g in s_all if g in candidate.var_names]
        g2m_use = [g for g in g2m_all if g in candidate.var_names]
        if len(s_use) < 5 or len(g2m_use) < 5:
            _warn('Too few cell-cycle genes matched in object; skipping score_cell_cycle.')
            cell_cycle = 'skipped_too_few_genes'
        else:
            score_cell_cycle(candidate, source='layer:' + _LOGNORM, s_genes=s_use, g2m_genes=g2m_use,
                             split_column=batch_column if multi else None, overwrite=overwrite,
                             inplace=True)
            regress = list(dict.fromkeys(regress + ['S_Score', 'G2M_Score']))
            cell_cycle = 'scored'

    n_hvg = int(candidate.var['highly_variable'].sum())
    if n_hvg < 2:
        raise ValueError('At least two variable features are required for PCA.')
    n_comps = min(50, candidate.n_obs - 1, n_hvg - 1)
    if n_comps < 2:
        raise ValueError('Insufficient cells or variable features for PCA.')
    used = [v for v in regress if v in candidate.obs]
    missing = [v for v in regress if v not in candidate.obs]
    if missing:
        _warn('Regression variable(s) not found in obs and ignored: ' + ', '.join(missing))
    scale_data(candidate, source='layer:' + _LOGNORM, layer=_SCALED, max_value=10,
               mask_var='highly_variable', allow_dense=True, max_dense_bytes=budget, route=flavor,
               vars_to_regress=used or None, overwrite=overwrite, inplace=True)
    run_pca(candidate, source='layer:' + _SCALED, route=flavor, n_comps=n_comps,
            mask_var='highly_variable', random_seed=seed, overwrite=overwrite, inplace=True)
    if multi:
        run_harmony(candidate, batch_column=batch_column, reduction='pca', key_added=_HARMONY,
                    random_seed=seed, lamb=lamb, max_iter_kmeans=20, epsilon_cluster=1e-5,
                    epsilon_harmony=1e-2, backend='harmony_r', overwrite=overwrite, inplace=True)
        harmony = 'harmony_r'
    else:
        if _HARMONY in candidate.obsm and not overwrite:
            raise ValueError(f'obsm[{_HARMONY!r}] exists; use overwrite=True')
        _warn(f'Only one group in {batch_column!r}; Harmony was not run and X_pca_harmony is a copy '
              'of X_pca.')
        candidate.obsm[_HARMONY] = np.array(candidate.obsm['X_pca'], copy=True)
        harmony = 'copy_of_pca'
        # Same default as the multi-batch path (run_harmony records it there).
        record_default_reduction(candidate, _HARMONY)
    config = dict(config_version='1.0', source=source, route=flavor, batch_column=batch_column,
                  batches=[str(b) for b in levels], n_cells=int(candidate.n_obs),
                  pct_mt='computed' if computed_mt else 'existing',
                  species=species,
                  mitochondrial_pattern=mitochondrial_pattern(species) if computed_mt else None,
                  n_variable_features=n_hvg,
                  hvg_batch_combine=flavor if multi else 'none',
                  excluded_genes=excluded_present, cell_cycle=cell_cycle,
                  sex_genes='off' if sex_species is None else sex_species,
                  n_sex_genes_excluded=len(sex_present),
                  vars_to_regress=used, missing_regress_variables=missing, n_comps=int(n_comps),
                  harmony=harmony, harmony_lambda='auto' if lamb is None else lamb,
                  random_seed=seed, lognorm_layer=_LOGNORM, scale_layer=_SCALED,
                  harmony_key=_HARMONY)
    _record(candidate, 'run_samples_integration', config)
    if inplace:
        return _commit(data, adata, candidate, wrapped)
    return sctidy_object(candidate, validate=False) if wrapped else candidate


def _resolution_grid(start, end, step):
    """R ``resolution_start + seq.int(0, count) * step`` rounded to 12 digits."""
    start, end = _real(start, 'resolution_start', False), _real(end, 'resolution_end', False)
    step = _real(step, 'resolution_step')
    if end < start:
        raise ValueError('resolution_end must be greater than or equal to resolution_start')
    count = int(np.floor((end - start) / step + np.sqrt(np.finfo(float).eps)))
    values = [round(start + i * step, 12) for i in range(count + 1)]
    values = [v for v in values if v <= end + 1e-10]
    if not values:
        raise ValueError('No valid clustering resolutions were generated.')
    if values[0] <= 0:
        raise ValueError('resolution_start must be > 0: find_clusters requires positive resolutions')
    return values


def _resolution_values(resolutions, start, end, step):
    if resolutions is None:
        return _resolution_grid(start, end, step)
    if isinstance(resolutions, (str, bytes)) or not isinstance(resolutions, Sequence) or not resolutions:
        raise ValueError('resolutions must be None or a nonempty sequence')
    values = [_real(v, 'resolution') for v in resolutions]
    if len(set(values)) != len(values):
        raise ValueError('resolutions must be unique')
    return values


def _usable_dims(adata, reduction, requested):
    """(use_rep, n_dims): Seurat ``1:dims`` capped at the reduction width (warns), >= 2."""
    from sctidy.core._api_utils import resolve_reduction
    use_rep = resolve_reduction(adata, reduction)
    width = np.asarray(adata.obsm[use_rep]).shape[1]
    n_dims = min(requested, width)
    if n_dims < requested:
        _warn(f'Requested dimensions beyond the available {width} dimensions were dropped; using '
              f'dims: 1:{n_dims}')
    if n_dims < 2:
        raise ValueError(f'Not enough dimensions available in reduction: {reduction}')
    return use_rep, n_dims


def _scanpy_clustering(data, *, reduction, dims, resolutions, resolution_start, resolution_end,
                       resolution_step, random_seed, cluster_prefix, default_resolution,
                       umap_min_dist, n_neighbors, spread, cluster_method, overwrite, inplace):
    """``run_samples_clustering(route='scanpy')``: _run_clustering on a private copy."""
    from sctidy.core._api_utils import cluster_column
    from sctidy.clustering.scanpy_clustering import _run_clustering
    from sctidy.core.tidy_object import sctidy_object
    _flag(inplace, 'inplace'); _flag(overwrite, 'overwrite')
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _writable(adata, not inplace)
    if adata.isbacked:
        raise ValueError('backed input unsupported; call .to_memory() explicitly')
    seed = _int(random_seed, 'random_seed', 0, _SEED_MAX)
    requested = _int(dims, 'dims', 1)
    min_dist = _real(umap_min_dist, 'umap_min_dist')
    if cluster_prefix is not None:
        _name(cluster_prefix, 'cluster_prefix')
    if not isinstance(cluster_method, str) or cluster_method not in _SCANPY_CLUSTER_METHODS:
        raise ValueError(f"route='scanpy' cluster_method must be one of {list(_SCANPY_CLUSTER_METHODS)}, "
                         f"not {cluster_method!r}")
    values = _resolution_values(resolutions, resolution_start, resolution_end, resolution_step)
    default = None if default_resolution is None else _real(default_resolution, 'default_resolution', False)
    n = adata.n_obs
    if n < 4:
        raise ValueError("route='scanpy' requires at least four cells")
    neighbors = min(15, n - 1) if n_neighbors is None else n_neighbors
    use_rep, n_dims = _usable_dims(adata, reduction, requested)
    columns = [cluster_column('scanpy', cluster_method, v, prefix=cluster_prefix) for v in values]
    candidate = _private_copy(adata)
    defaults = _registry.section(candidate, _registry.DEFAULTS)
    if overwrite and defaults.get('idents') in columns:
        # An earlier run made one of these columns the active identity; it is replaced below.
        _registry.set_field(candidate, _registry.DEFAULTS,
                            {k: v for k, v in defaults.items() if k != 'idents'})
    candidate = _run_clustering(candidate, reduction=reduction, resolutions=values, n_pcs=n_dims,
                               cluster_method=cluster_method, cluster_prefix=cluster_prefix,
                               n_neighbors=neighbors, min_dist=min_dist, spread=spread,
                               random_seed=seed, overwrite=overwrite)
    identity = columns[-1]
    selected = 'unset'
    if default is not None:
        matches = [c for v, c in zip(values, columns) if abs(v - default) <= 1e-10]
        if len(matches) == 1:
            identity = selected = matches[0]
        else:
            _warn(f'Requested default_resolution not found: {default!r}')
            selected = 'not_found'
    sctidy_object(candidate, validate=False).set_idents(identity, inplace=True)
    config = dict(route='scanpy', config_version='1.0', use_rep=use_rep, dims_requested=requested,
                  n_dims=int(n_dims), n_neighbors=int(neighbors), resolutions=values,
                  cluster_columns=columns, algorithm=cluster_method, random_seed=seed,
                  cluster_prefix='unset' if cluster_prefix is None else cluster_prefix,
                  umap_min_dist=min_dist, umap_spread=float(spread),
                  default_resolution='unset' if default is None else default,
                  default_column=selected, idents=identity)
    _record(candidate, 'run_samples_clustering', config)
    if inplace:
        return _commit(data, adata, candidate, wrapped)
    return sctidy_object(candidate, validate=False) if wrapped else candidate


_METHODS = ('seurat', 'scanpy')
#: route='seurat' cluster_method -> FindClusters algorithm (first is the default).
_SEURAT_CLUSTER_METHODS = {'louvain': 1, 'louvain_mlr': 2, 'slm': 3, 'leiden': 4}
#: route='scanpy' cluster_methods (first is the default); see graph_clusters.CLUSTER_METHODS.
_SCANPY_CLUSTER_METHODS = ('leiden', 'leiden_leidenalg', 'louvain', 'louvain_vtraag')


@sctidy_io(wrap='input')
@single_threaded
def run_samples_clustering(data, *, route=None, reduction='pca_harmony', dims=30,
                           resolutions=None, resolution_start=0.1, resolution_end=0.9,
                           resolution_step=0.1, random_seed=42, cluster_prefix=None,
                           default_resolution=None, umap_min_dist=None, n_neighbors=None,
                           spread=None, cluster_method=None, leiden_method=None, overwrite=False,
                           inplace=False):
    """Neighbour graph, clusters over a resolution grid and UMAP in one call (Seurat or Scanpy route).

    ``route='seurat'`` mirrors ``run_seurat_clustering.R`` with existing scTidy
    functions: ``build_neighbors(route='seurat', reduction, dims,
    n_neighbors=min(20, n_cells - 1))`` (graphs ``obsp['snn']`` and
    ``obsp['snn_nn']``), ``find_clusters(route='seurat')`` (``random_seed``)
    for every resolution, and ``run_seurat_umap(reduction,
    dims, n_neighbors=min(30, n_cells - 1), min_dist=umap_min_dist, random_seed)``
    into ``obsm['X_umap']``. ``cluster_method`` picks the Seurat ``FindClusters``
    algorithm: ``'louvain'`` (1), ``'louvain_mlr'`` (2), ``'slm'`` (3) or ``'leiden'``
    (4). Label columns are ``seurat_<cluster_method>_res_<r>``
    (``seurat_leiden_igraph_res_<r>`` for ``leiden_method='igraph'``). Arguments left
    ``None`` follow the object's workflow (``set_workflow``): ``'sctidy'`` (default)
    runs the Seurat route with weighted igraph Leiden, ``'seurat_default'`` the Seurat
    route with Louvain, ``'scanpy_default'`` the Scanpy route.

    ``route='scanpy'`` is the one-step scanpy route on the same reduction and
    dimensions: scanpy neighbours (``n_neighbors``, default 15) in
    ``obsp['connectivities']``/``obsp['distances']``, the ``cluster_method``
    partition for every resolution, and scanpy UMAP (``umap_min_dist`` default
    0.5, ``spread`` default 1.0) into ``obsm['X_umap']``. ``cluster_method`` is
    ``'leiden'`` (default, igraph Leiden), ``'leiden_leidenalg'`` (scanpy's
    default leidenalg flavor), ``'louvain'`` (igraph multilevel Louvain) or
    ``'louvain_vtraag'`` (scanpy's default vtraag flavor). Label columns are
    ``scanpy_<cluster_method>_res_<r>``.
    Both routes use ``random_seed=42``. For other graph or UMAP keys, call the
    single steps (``build_neighbors``, ``find_clusters``,
    ``run_scanpy_umap``) directly.

    ``r`` comes from ``_api_utils.format_resolution`` (``seurat_louvain_res_0_5``);
    ``cluster_prefix`` is prepended when given. ``dims`` is Seurat ``1:dims``:
    dimensions beyond the reduction width are dropped with a warning, and fewer
    than two remaining raise. The active identity
    (``uns['sctidy']['defaults']['idents']``, ``sctidy_object.set_idents``) is the
    last resolution column, or the ``default_resolution`` column when that matches
    one resolution within 1e-10; a ``default_resolution`` that matches none warns,
    as in R. Arguments of one route only raise for the other route.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned) with at least three cells (four for
        ``route='scanpy'``).
    route : default None
        ``'seurat'`` (SNN graph, Seurat FindClusters, Seurat RunUMAP) or ``'scanpy'`` (scanpy
        neighbours, scanpy Leiden/Louvain, scanpy UMAP); ``None`` follows the object's workflow
        (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
    reduction : default 'pca_harmony'
        Lowercase reduction name (``'pca_harmony'`` reads ``obsm['X_pca_harmony']``).
    dims : default 30
        Positive integer; the leading ``dims`` columns are used (Seurat ``dims = 1:dims``).
    resolutions : default None
        Optional explicit sequence of unique positive resolutions; ``None`` builds the R grid from
        ``resolution_start``, ``resolution_end`` and ``resolution_step``.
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
        Resolution whose labels become the active identity (match within 1e-10); a value matching
        none warns, as in R; ``None`` keeps the last resolution.
    umap_min_dist : default None
        Positive UMAP ``min_dist``; ``None`` uses 0.3 (``'seurat'``) or 0.5 (``'scanpy'``).
    n_neighbors : default None
        ``route='scanpy'`` only: integer in [2, n_cells-1]; ``None`` uses ``min(15, n_cells - 1)``.
    spread : default None
        ``route='scanpy'`` only: positive UMAP spread (>= ``umap_min_dist``); ``None`` uses 1.0.
    cluster_method : default None
        Clustering algorithm; ``None`` uses the workflow's choice. ``route='seurat'``:
        ``'louvain'`` (``'seurat_default'`` workflow), ``'louvain_mlr'``, ``'slm'`` or ``'leiden'``
        (Seurat algorithms 1-4; the other workflows). ``route='scanpy'``: ``'leiden'`` (default),
        ``'leiden_leidenalg'``, ``'louvain'`` or ``'louvain_vtraag'`` (the last needs the
        ``louvain`` package).
    leiden_method : default None
        ``route='seurat'``, ``cluster_method='leiden'`` only (Seurat ``leiden_method``):
        ``'igraph'`` (weighted SNN, columns ``seurat_leiden_igraph_res_<r>``) or ``'leidenbase'``
        (Seurat's default; unweighted, needs leidenalg); ``None`` uses ``'leidenbase'`` under the
        ``'seurat_default'`` workflow and ``'igraph'`` otherwise.
    overwrite : default False
        Bool; allow replacing existing graphs, label columns and UMAP of an earlier run.
    inplace : default False
        Bool; modify and return ``data``.

    Returns
    -------
    Object of the input type with the neighbour graph, one categorical label column per resolution,
    ``obsm['X_umap']``, the active identity, and a record in
    ``uns['sctidy']['workflows']['run_samples_clustering']`` (``route`` included).

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import run_samples_clustering
    >>> adata = run_samples_clustering(adata, route='seurat', reduction='pca_harmony', dims=30, default_resolution=0.5)
    """
    method = _workflow.route(data, route)
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f"route must be 'seurat' or 'scanpy', not {method!r}")
    if method == 'seurat':
        given = [k for k, v in (('n_neighbors', n_neighbors), ('spread', spread)) if v is not None]
        if given:
            raise ValueError(f"{', '.join(given)} apply to route='scanpy' only")
        if leiden_method is not None and cluster_method is not None and cluster_method != 'leiden':
            raise ValueError("leiden_method applies to cluster_method='leiden' only")
        cluster_method, leiden_method = _workflow.seurat_clustering(data, cluster_method, leiden_method)
        if not isinstance(cluster_method, str) or cluster_method not in _SEURAT_CLUSTER_METHODS:
            raise ValueError(f"route='seurat' cluster_method must be one of "
                             f"{list(_SEURAT_CLUSTER_METHODS)}, not {cluster_method!r}")
        if leiden_method is not None and cluster_method != 'leiden':
            raise ValueError("leiden_method applies to cluster_method='leiden' only")
        if cluster_method == 'leiden':
            if leiden_method not in ('igraph', 'leidenbase'):
                raise ValueError(f"leiden_method must be 'igraph' or 'leidenbase', not {leiden_method!r}")
    elif leiden_method is not None:
        raise ValueError("leiden_method applies to route='seurat' only")
    min_dist = (0.3 if method == 'seurat' else 0.5) if umap_min_dist is None else umap_min_dist
    if method == 'scanpy':
        return _scanpy_clustering(
            data, reduction=reduction, dims=dims, resolutions=resolutions,
            resolution_start=resolution_start, resolution_end=resolution_end,
            resolution_step=resolution_step, random_seed=random_seed, cluster_prefix=cluster_prefix,
            default_resolution=default_resolution, umap_min_dist=min_dist, n_neighbors=n_neighbors,
            spread=1.0 if spread is None else spread,
            cluster_method='leiden' if cluster_method is None else cluster_method,
            overwrite=overwrite, inplace=inplace)
    umap_min_dist = min_dist
    from sctidy.core._api_utils import cluster_column
    from sctidy.pp.snn_graph import _build_snn_graph, run_seurat_umap
    from sctidy.clustering.snn_clusters import _find_snn_clusters
    from sctidy.core.tidy_object import sctidy_object
    _flag(inplace, 'inplace'); _flag(overwrite, 'overwrite')
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _writable(adata, not inplace)
    if adata.isbacked:
        raise ValueError('backed input unsupported; call .to_memory() explicitly')
    seed = _int(random_seed, 'random_seed', 0, _SEED_MAX)
    requested = _int(dims, 'dims', 1)
    min_dist = _real(umap_min_dist, 'umap_min_dist')
    if cluster_prefix is not None:
        _name(cluster_prefix, 'cluster_prefix')
    values = _resolution_values(resolutions, resolution_start, resolution_end, resolution_step)
    default = None if default_resolution is None else _real(default_resolution, 'default_resolution', False)
    n = adata.n_obs
    if n < 3:
        raise ValueError('At least three cells are required for neighbors and UMAP.')
    use_rep, n_dims = _usable_dims(adata, reduction, requested)
    candidate = _private_copy(adata)
    _build_snn_graph(candidate, reduction=reduction, n_dims=n_dims, k_param=min(20, n - 1),
                    overwrite=overwrite, inplace=True)
    _find_snn_clusters(candidate, graph_key='snn', resolutions=values,
                      algorithm=_SEURAT_CLUSTER_METHODS[cluster_method],
                      random_seed=seed, cluster_prefix=cluster_prefix,
                      leiden_method=leiden_method or 'leidenbase', overwrite=overwrite,
                      inplace=True)
    run_seurat_umap(candidate, reduction=reduction, dims=n_dims, n_neighbors=min(30, n - 1),
                    min_dist=min_dist, random_seed=seed, overwrite=overwrite, inplace=True)
    token = 'leiden_igraph' if leiden_method == 'igraph' else cluster_method
    columns = [cluster_column('seurat', token, v, prefix=cluster_prefix) for v in values]
    identity = columns[-1]
    selected = 'unset'
    if default is not None:
        matches = [c for v, c in zip(values, columns) if abs(v - default) <= 1e-10]
        if len(matches) == 1:
            identity = selected = matches[0]
        else:
            _warn(f'Requested default_resolution not found: {default!r}')
            selected = 'not_found'
    sctidy_object(candidate, validate=False).set_idents(identity, inplace=True)
    config = dict(config_version='1.0', use_rep=use_rep, dims_requested=requested, n_dims=int(n_dims),
                  k_param=int(min(20, n - 1)), resolutions=values, cluster_columns=columns,
                  algorithm=cluster_method, random_seed=seed,
                  leiden_method='not_applicable' if leiden_method is None else leiden_method,
                  cluster_prefix='unset' if cluster_prefix is None else cluster_prefix,
                  umap_n_neighbors=int(min(30, n - 1)), umap_min_dist=min_dist,
                  default_resolution='unset' if default is None else default,
                  default_column=selected, idents=identity)
    _record(candidate, 'run_samples_clustering', {'route': 'seurat', **config})
    if inplace:
        return _commit(data, adata, candidate, wrapped)
    return sctidy_object(candidate, validate=False) if wrapped else candidate


# --- rerun_umap -------------------------------------------------------------------------------------

#: Functions that write a UMAP and whose recorded arguments let rerun_umap repeat it.
_UMAP_RERUNNABLE = ('run_seurat_umap', 'run_scanpy_umap', 'run_samples_clustering', 'rerun_umap',
                    'rerun_subclustering')
#: Functions that write a UMAP rerun_umap cannot repeat.
_UMAP_OTHER_WRITERS = ('map_umap_to_monocle3', 'reduce_monocle3_dimension',
                       'run_scanpy_label_transfer')
#: Functions that replace the embedding a Seurat-route UMAP is computed from.
_REDUCTION_WRITERS = ('run_pca', 'run_harmony', 'run_seurat_integration', 'run_fastmnn',
                      'run_samples_integration', 'run_sctransform', 'rerun_subclustering')


def _umap_writes(name, args, key):
    """True when a recorded call of ``name`` with arguments ``args`` wrote ``obsm['X_<key>']``."""
    if name == 'run_seurat_umap':
        return args.get('reduction_name', 'umap') == key
    if name == 'run_scanpy_umap':
        return args.get('key_added', 'umap') == key
    if name in ('run_samples_clustering', 'rerun_subclustering'):
        return key == 'umap'
    if name == 'rerun_umap':
        return (args.get('key_added') or args.get('umap_key', 'umap')) == key
    return key == 'umap' or key in {v for v in args.values() if isinstance(v, str)}


def _umap_spec(adata, rows, key, before):
    """(route, keyword arguments, index of the producing call) for the UMAP ``key``.

    ``rows`` are (function, arguments) pairs of the history; only rows before ``before`` count.
    """
    for i in range(before - 1, -1, -1):
        name, args = rows[i]
        if name in _UMAP_OTHER_WRITERS and _umap_writes(name, args, key):
            raise ValueError(f"obsm['X_{key}'] was last written by {name}, which rerun_umap cannot "
                             'repeat; call run_seurat_umap or run_scanpy_umap with explicit arguments')
        if name not in _UMAP_RERUNNABLE or not _umap_writes(name, args, key):
            continue
        if name == 'rerun_umap':
            route, kwargs, origin = _umap_spec(adata, rows, args.get('umap_key', 'umap'), i)
            kwargs = {**kwargs, **{k: args[k] for k in ('random_seed', 'min_dist', 'spread')
                                   if args.get(k) is not None}}
            return route, kwargs, origin
        if name in ('run_samples_clustering', 'rerun_subclustering'):
            # rerun_subclustering ends with run_samples_clustering on its child.
            config = _registry.section(adata, _registry.WORKFLOWS).get('run_samples_clustering')
            if not isinstance(config, Mapping) or 'umap_min_dist' not in config:
                raise ValueError("the run_samples_clustering record (uns['sctidy']['workflows']) is "
                                 'missing; call run_seurat_umap or run_scanpy_umap with explicit arguments')
            if config.get('route') == 'scanpy':
                return 'scanpy', dict(neighbors_key='neighbors', min_dist=config['umap_min_dist'],
                                      spread=config['umap_spread'], n_components=2,
                                      random_seed=config['random_seed']), i
            return 'seurat', dict(reduction=args.get('reduction', 'pca_harmony'), dims=config['n_dims'],
                                  n_neighbors=config['umap_n_neighbors'],
                                  min_dist=config['umap_min_dist'], random_seed=config['random_seed']), i
        if name == 'run_seurat_umap':
            skip = ('reduction_name', 'overwrite', 'inplace')
            return 'seurat', {k: v for k, v in args.items() if k not in skip}, i
        skip = ('key_added', 'overwrite', 'inplace')
        return 'scanpy', {k: v for k, v in args.items() if k not in skip}, i
    raise ValueError(f"no recorded scTidy call wrote obsm['X_{key}'] (e.g. a UMAP imported with the "
                     'object); call run_seurat_umap or run_scanpy_umap with explicit arguments')


@sctidy_io(wrap='input')
@single_threaded
def rerun_umap(data: Data, *, random_seed=None, umap_key='umap', key_added=None, min_dist=None,
               spread=None, overwrite=False, inplace=False) -> Data:
    """Recompute an existing UMAP from its recorded input and arguments, changing only the seed
    (and optionally ``min_dist``/``spread``); graphs and cluster labels are not touched.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object with the UMAP and its analysis history.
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
        Bool; allow replacing an existing ``key_added`` output (replacing ``umap_key`` itself needs
        no flag).
    inplace : default False
        Bool; modify and return ``data``.

    Returns
    -------
    Object of the input type with the recomputed UMAP and a record in
    ``uns['sctidy']['workflows']['rerun_umap']`` (route, source call and the arguments used).

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import rerun_umap
    >>> adata = rerun_umap(adata, random_seed=7, key_added='umap_seed7')
    """
    from anndata import AnnData
    from sctidy.core.history import get_history
    if not isinstance(data, AnnData):
        raise TypeError(f'data must be AnnData or sctidy_object, not {type(data).__name__}')
    for value, name in ((umap_key, 'umap_key'), (key_added, 'key_added')):
        if value is None and name == 'key_added':
            continue
        if not isinstance(value, str) or not value or value.startswith('X_'):
            raise ValueError(f"{name} must be a UMAP name without the 'X_' prefix "
                             f"(e.g. 'umap'), not {value!r}")
    if 'X_' + umap_key not in data.obsm:
        raise ValueError(f"obsm['X_{umap_key}'] not found")
    for value, name in ((overwrite, 'overwrite'), (inplace, 'inplace')):
        if not isinstance(value, bool):
            raise TypeError(f'{name} must be a bool')
    history = get_history(data)
    rows = [(str(r['function']).split('.')[-1],
             {**(r['defaults'] if isinstance(r['defaults'], dict) else {}),
              **(r['params'] if isinstance(r['params'], dict) else {})})
            for _, r in history.iterrows()]
    route, kwargs, origin = _umap_spec(data, rows, umap_key, len(rows))
    later = [(name, args) for name, args in rows[origin + 1:]]
    if route == 'seurat':
        changed = [name for name, _ in later if name in _REDUCTION_WRITERS]
        what = f"reduction '{kwargs.get('reduction')}'"
    else:
        changed = [name for name, args in later if name == 'build_neighbors' or (
            name in ('run_samples_clustering', 'rerun_subclustering') and args.get('route') == 'scanpy')]
        what = f"graph '{kwargs.get('neighbors_key')}'"
    if changed:
        raise ValueError(f'the {what} may have changed since the UMAP was computed ({changed[0]} ran '
                         'after it); call run_seurat_umap or run_scanpy_umap with explicit arguments')
    kwargs.update({k: v for k, v in (('random_seed', random_seed), ('min_dist', min_dist),
                                     ('spread', spread)) if v is not None})
    output = umap_key if key_added is None else key_added
    replace = overwrite or output == umap_key
    if route == 'seurat':
        from sctidy.pp.snn_graph import run_seurat_umap as function
        name = 'reduction_name'
    else:
        from sctidy.pp.dimensionality import run_scanpy_umap as function
        name = 'key_added'
    # Recorded rows also carry the data summary; keep the keyword arguments of the UMAP call.
    allowed = [p.name for p in inspect.signature(function).parameters.values()
               if p.kind is inspect.Parameter.KEYWORD_ONLY
               and p.name not in (name, 'overwrite', 'inplace')]
    kwargs = {k: kwargs[k] for k in allowed if k in kwargs}
    result = function(data, **kwargs, **{name: output}, overwrite=replace, inplace=inplace)
    target = data if inplace else result
    _record(target, 'rerun_umap', dict(route=route, umap_key=umap_key, key_added=output,
                                       source=rows[origin][0],
                                       arguments={k: v for k, v in kwargs.items() if v is not None}))
    return target

#: uns['sctidy'] records of the parent's processing; they describe slots the child recomputes.
_PARENT_RECORDS = ('scanpy_workflow', 'dimensionality', 'integration', 'workflows', 'snn_clustering',
                   'reductions', 'subcluster')
#: obsm entries that belong to the cells themselves and stay with the selected cells.
_CELL_OBSM = ('spatial',)


def _fresh_child(a, ids, groupby):
    """Selected cells without the parent's processing results (as R ``subset`` + reprocessing).

    Counts, other layers, obs/var metadata, raw, spatial coordinates and records stay; the
    parent's normalised/scaled layers, HVG columns, embeddings, graphs, loadings and cluster
    label columns (other than ``groupby``) are removed, so every result of the child is its own.
    """
    import warnings
    from sctidy.pp.scanpy_workflow import HVG_COLUMNS
    from sctidy.core.single_cell import subset_by_ids
    from sctidy.core._adata_utils import _detach
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='subset inherits representations')
        child = _detach(subset_by_ids(a, obs_ids=ids))
    root = dict(_registry.root(child))
    clusters = dict(_registry.section(child, _registry.CLUSTER_COLUMNS))
    old = [c for c in clusters if c != groupby]
    child.obs = child.obs.drop(columns=[c for c in old if c in child.obs])
    child.var = child.var.drop(columns=[c for c in HVG_COLUMNS if c in child.var])
    for axis, keep in (('obsm', _CELL_OBSM), ('obsp', ()), ('varm', ()), ('layers', None)):
        store = getattr(child, axis)
        drop = [_LOGNORM, _SCALED] if keep is None else [k for k in store if k not in keep]
        for key in drop:
            if key in store:
                del store[key]
    uns = dict(child.uns)
    for key, value in list(uns.items()):
        if (key in ('hvg', 'pca', 'umap', 'neighbors')
                or (isinstance(value, Mapping) and 'connectivities_key' in value)
                or (key.endswith('_colors') and key[:-len('_colors')] in old)):
            del uns[key]
    child.uns = uns
    for key in _PARENT_RECORDS:
        if root.pop(key, None) is not None:
            _registry.drop_field(child, key)
    if root.pop(_registry.CLUSTER_COLUMNS, None) is not None:
        _registry.drop_field(child, _registry.CLUSTER_COLUMNS)
    updates = {}
    if groupby in clusters:
        updates[_registry.CLUSTER_COLUMNS] = {groupby: clusters[groupby]}
    updates[_registry.DEFAULTS] = {k: v for k, v in dict(root.get(_registry.DEFAULTS, {})).items()
                                   if k != 'idents'}
    updates[_registry.SOURCES] = {k: v for k, v in dict(root.get(_registry.SOURCES, {})).items()
                                  if k not in ('layer:' + _LOGNORM, 'layer:' + _SCALED)}
    _registry.update_root(child, updates)
    prune_artifact_records(child)   # the parent's embeddings are gone; drop records naming them
    return child


def _label_columns(child, route, cluster_method, leiden_method, resolutions, resolution_start,
                   resolution_end, resolution_step, cluster_prefix):
    """Label columns run_samples_clustering will write (checked before the reprocessing)."""
    from sctidy.core._api_utils import cluster_column
    method = _workflow.route(child, route)
    values = _resolution_values(resolutions, resolution_start, resolution_end, resolution_step)
    if method == 'seurat':
        cluster_method, leiden_method = _workflow.seurat_clustering(child, cluster_method, leiden_method)
        token = 'leiden_igraph' if cluster_method == 'leiden' and leiden_method == 'igraph' \
            else cluster_method
    else:
        token = 'leiden' if cluster_method is None else cluster_method
    return [cluster_column(method, token, v, prefix=cluster_prefix) for v in values]


@single_threaded
def rerun_subclustering(data: Data, *, groupby=None, groups, resolutions=None, source=None, route=None,
                        batch_column=None, n_top_genes=2000,
                        exclude_genes=None, exclude_sex_genes=False,
                        run_cell_cycle=False, s_genes=None, g2m_genes=None, vars_to_regress=None,
                        harmony_lambda=1.0, dims=30, resolution_start=0.1, resolution_end=0.9,
                        resolution_step=0.1, cluster_method=None, leiden_method=None,
                        cluster_prefix=None, default_resolution=None, umap_min_dist=None,
                        n_neighbors=None, spread=None, random_seed=42,
                        max_dense_bytes=20_000_000_000) -> Data:
    """Reintegrate, reduce and recluster the selected groups as a new object.

    The selected cells are taken out of the parent without its processing
    results (normalised and scaled layers, variable genes, PCA, Harmony, UMAP,
    graphs and cluster columns other than ``groupby``), then processed again by
    the sample workflow: ``run_samples_integration`` (normalisation, variable
    genes, scaling, PCA and Harmony across ``batch_column``; one batch among
    the selected cells skips Harmony with a warning) and
    ``run_samples_clustering`` (graph, clusters and UMAP from
    ``obsm['X_pca_harmony']``). Variable genes, PCs and the UMAP therefore
    describe the selected cells only, and the child's ``X_umap`` is its own
    layout. Arguments left ``None`` follow the object's workflow
    (``set_workflow``) exactly as in those two functions, so the child is
    processed like its parent. The parent is not modified; labels go back with
    ``transfer_cell_labels``. Use ``find_subclusters`` to subcluster on the
    parent's graph instead.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned).
    groupby : default None
        Existing obs column holding group labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    groups : required
        Nonempty sequence of unique labels that all occur in ``groupby``; at least four cells must
        be selected.
    resolutions : default None
        Optional explicit sequence of unique positive resolutions; ``None`` builds the grid from
        ``resolution_start``, ``resolution_end`` and ``resolution_step``.
    source : default None
        Integer counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``); ``None`` uses the source
        the parent was integrated from (``run_samples_integration`` record), else the registered
        raw-counts source.
    route : default None
        ``'seurat'`` or ``'scanpy'`` for integration and clustering; ``None`` follows the workflow:
        ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
    batch_column : default None
        Obs column of batch labels for the HVG consensus and Harmony; ``None`` uses the parent's
        ``run_samples_integration`` batch column, else ``'sample_id'``.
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
        As in ``run_samples_integration``: ``None`` regresses ``pct_mt`` on the Seurat route and
        nothing on the Scanpy route.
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
        Active identity to set: ``None`` keeps the last resolution, a positive number selects the
        resolution column matching that resolution (within 1e-10) and ``'stability'`` selects the
        stability-centre column (highest median pairwise adjusted Rand index among the resolution
        columns; ties go to the later column; needs at least three resolutions and at least two
        clusters). The choice is recorded in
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
    New object of the input type holding the selected cells, with the outputs of
    ``run_samples_integration`` and ``run_samples_clustering`` (their records in
    ``uns['sctidy']['workflows']``), the active identity and the record
    ``uns['sctidy']['subcluster']`` (``groupby``, ``groups``, ``route``, ``source``,
    ``batch_column``, ``harmony``, ``cluster_columns``, cell IDs).

    Examples
    --------
    >>> from sctidy.workflows.samples_workflow import rerun_subclustering
    >>> sub = rerun_subclustering(adata, groupby='celltype', groups=['T cell'], resolutions=[0.3, 0.5])
    >>> sub = rerun_subclustering(adata, groupby='celltype', groups=['T cell'], resolutions=[0.3, 0.5], n_top_genes=1500, dims=20, cluster_prefix='t')
    """
    groupby = resolve_groupby(data, groupby, caller='rerun_subclustering')
    from sctidy.clustering.subcluster import _finish, _selection
    a, ids, wrapped = _selection(data, groupby, groups)
    if len(ids) < 4:
        raise ValueError('rerun_subclustering requires at least four selected cells')
    if route is not None and route not in ('seurat', 'scanpy'):
        raise ValueError("route must be 'seurat', 'scanpy' or None (the workflow's route)")
    stability = default_resolution == 'stability'
    if default_resolution is not None and not stability:
        if (isinstance(default_resolution, str) or isinstance(default_resolution, (bool, np.bool_))
                or not isinstance(default_resolution, numbers.Real)
                or not np.isfinite(default_resolution) or default_resolution <= 0):
            raise ValueError("default_resolution must be None, a positive number or 'stability'")
        default_resolution = float(default_resolution)
    parent = _registry.section(a, _registry.WORKFLOWS).get('run_samples_integration', {})
    parent = parent if isinstance(parent, dict) else {}
    if batch_column is None:
        recorded = parent.get('batch_column')
        batch_column = recorded if isinstance(recorded, str) and recorded in a.obs else 'sample_id'
    if not isinstance(batch_column, str) or batch_column not in a.obs:
        raise ValueError(f'batch_column {batch_column!r} not found in obs; pass the obs column '
                         'that holds the samples (one value for all cells skips Harmony)')
    if source is None:
        recorded = parent.get('source')
        if isinstance(recorded, str) and (recorded == 'X' or recorded == 'raw'
                                          or recorded.removeprefix('layer:') in a.layers):
            source = recorded
    child = _fresh_child(a, ids, groupby)
    if cluster_prefix is not None:
        _name(cluster_prefix, 'cluster_prefix')
    columns = _label_columns(child, route, cluster_method, leiden_method, resolutions,
                             resolution_start, resolution_end, resolution_step, cluster_prefix)
    taken = [c for c in columns if c in child.obs]
    if taken:
        raise ValueError(f'label column(s) {taken} already exist in obs (e.g. groupby); pass '
                         'cluster_prefix to name the subcluster columns')
    run_samples_integration(
        child, source=source, route=route, batch_column=batch_column,
        n_top_genes=n_top_genes, exclude_genes=exclude_genes,
        exclude_sex_genes=exclude_sex_genes, run_cell_cycle=run_cell_cycle, s_genes=s_genes,
        g2m_genes=g2m_genes, vars_to_regress=vars_to_regress, harmony_lambda=harmony_lambda,
        random_seed=random_seed, max_dense_bytes=max_dense_bytes, inplace=True)
    run_samples_clustering(
        child, route=route, reduction='pca_harmony', dims=dims, resolutions=resolutions,
        resolution_start=resolution_start, resolution_end=resolution_end,
        resolution_step=resolution_step, random_seed=random_seed, cluster_prefix=cluster_prefix,
        default_resolution=None if stability else default_resolution, umap_min_dist=umap_min_dist,
        n_neighbors=n_neighbors, spread=spread, cluster_method=cluster_method,
        leiden_method=leiden_method, inplace=True)
    workflows = _registry.section(child, _registry.WORKFLOWS)
    integration = workflows['run_samples_integration']
    clustering = workflows['run_samples_clustering']
    columns = list(clustering['cluster_columns'])
    values = [float(v) for v in clustering['resolutions']]
    resolution_selection = None
    idents = clustering['idents']
    if stability:
        from sctidy.clustering.subcluster import _stability_selection
        selected, _, resolution_selection = _stability_selection(
            child.obs[columns], columns, values, caller='rerun_subclustering')
        set_idents(child, selected, inplace=True)
        clustering = {**clustering, 'default_resolution': 'stability',
                      'default_column': selected, 'idents': selected}
        _registry.set_field(child, _registry.WORKFLOWS,
                            {**workflows, 'run_samples_clustering': clustering})
        idents = selected
    elif default_resolution is not None:
        matches = [c for v, c in zip(values, columns)
                   if abs(v - default_resolution) <= 1e-10]
        resolution_selection = {'method': 'resolution',
                                'selected': matches[0] if len(matches) == 1 else None,
                                'selected_resolution': float(default_resolution),
                                'n_resolutions': len(columns)}
    extra = {} if resolution_selection is None else {'resolution_selection': resolution_selection}
    return _finish(child, wrapped, mode='rerun', groupby=groupby, groups=groups,
        parent_n_obs=a.n_obs, seed=random_seed, route=integration['route'],
        source=integration['source'], batch_column=batch_column,
        harmony=integration['harmony'], cluster_columns=columns,
        idents=idents, use_rep='X_pca_harmony', umap_key='X_umap',
        embedding_semantics='fresh_subset_umap', graph_semantics='fresh_subset_graph', **extra)
