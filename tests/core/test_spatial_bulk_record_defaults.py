"""Spatial, bulk and violin defaults follow the object records (2026-12-17).

Synthetic data only.

* ``plot_expression_violin`` routes a bulk object to the bulk (sample-level) branch; the
  source and ``log_transform`` follow ``value_type``; ``groupby=None`` takes the active
  identity for cells and is required for bulk input. The single-cell violin functions
  reject bulk objects.
* ``annotation_column=None`` of the spatial neighborhood functions takes the active identity.
* ``library_column=None`` of the spatial functions takes the library column recorded at load
  (``uns['sctidy']['spatial']['library_column']``), kept by subset/merge/split.
* Bulk DE tables carry the object's species in ``attrs['species']``, read by ORA.
"""
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core._library import recorded_library_column, resolve_library_column
from sctidy.io.object_io import create_sc_object
from sctidy.io.spatial_io import read_stereoseq
from sctidy.plotting.expression_violin import (compare_sc_violin_groups, plot_expression_violin,
                                               plot_sc_violin, prepare_sc_violin)
from sctidy.spatial.analysis import (build_spatial_neighbors, spatial_autocorrelation,
                                     summarize_spatial_neighborhoods)
from sctidy.spatial.neighborhood_statistics import spatial_neighborhood_enrichment
from sctidy.workflows.samples_workflow import _merge_samples, set_idents, set_species

GROUPS = ['A', 'A', 'A', 'B', 'B', 'B']
SAMPLES = [f's{i}' for i in range(6)]
GENES = [f'G{i}' for i in range(8)]


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def _bulk_frame(seed=0):
    rng = np.random.default_rng(seed)
    values = rng.poisson(40, (6, 8)).astype(float)
    values[3:, 0] *= 4                            # G0 is higher in group B
    return pd.DataFrame(values, index=SAMPLES, columns=GENES)


def _bulk(value_type='counts', species=None):
    obs = pd.DataFrame({'condition': GROUPS, 'donor': [f'd{i}' for i in range(6)]}, index=SAMPLES)
    frame = _bulk_frame()
    obj = create_sc_object(frame if value_type == 'counts' else frame / 10, obs=obs,
                           data_type='bulk', value_type=value_type)
    return obj if species is None else set_species(obj, species)


def _cells(idents=None):
    rng = np.random.default_rng(3)
    a = ad.AnnData(np.log1p(rng.poisson(3, (40, 5)).astype(float)),
                   obs=pd.DataFrame({'cluster': np.repeat(['c0', 'c1'], 20)},
                                    index=[f'cell{i}' for i in range(40)]),
                   var=pd.DataFrame(index=[f'g{j}' for j in range(5)]))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}, 'defaults': {'source': 'X'}}
    return a if idents is None else set_idents(a, idents)


# Bulk objects in plot_expression_violin ------------------------------------------------------

def test_bulk_object_takes_the_bulk_branch_with_table_statistics():
    obj = _bulk()
    by_object = _quiet(plot_expression_violin, obj, ['G0', 'G1'], 'condition', [('B', 'A')])
    frame = _bulk_frame()
    expression = frame.T.reset_index(names='gene')
    metadata = pd.DataFrame({'sample_id': SAMPLES, 'condition': GROUPS})
    by_table = _quiet(plot_expression_violin, expression, ['G0', 'G1'], 'condition', [('B', 'A')],
                      sample_metadata=metadata)
    # Counts are linear: the object default is log2(x + 1), the table default too.
    for column in ('p_value', 'fdr'):
        np.testing.assert_allclose(by_object['stats'][column].to_numpy(),
                                   by_table['stats'][column].to_numpy())
    # One point per sample, sample IDs from obs_names.
    assert set(by_object['sample_metadata']['obs_id']) == set(SAMPLES)


@pytest.mark.parametrize('value_type, expected', [('counts', True), ('tpm', True), ('fpkm', True),
                                                  ('log_expression', False)])
def test_value_type_sets_log_transform(value_type, expected):
    obj = _bulk(value_type)
    inferred = _quiet(plot_expression_violin, obj, ['G0'], 'condition', [('B', 'A')])
    explicit = _quiet(plot_expression_violin, obj, ['G0'], 'condition', [('B', 'A')],
                      log_transform=expected)
    pd.testing.assert_frame_equal(inferred['stats'], explicit['stats'])
    pd.testing.assert_frame_equal(inferred['df'], explicit['df'])


def test_ambiguous_value_type_requires_log_transform():
    obj = _bulk('protein')
    with pytest.raises(ValueError, match='log_transform'):
        _quiet(plot_expression_violin, obj, ['G0'], 'condition', [('B', 'A')])
    result = _quiet(plot_expression_violin, obj, ['G0'], 'condition', [('B', 'A')],
                    log_transform=False)
    assert len(result['stats']) == 1
    with pytest.raises(ValueError, match='already'):
        _quiet(plot_expression_violin, _bulk('log_expression'), ['G0'], 'condition',
               [('B', 'A')], log_transform=True)


def test_bulk_input_requires_groupby():
    with pytest.raises(ValueError, match='bulk object has no active identity'):
        _quiet(plot_expression_violin, _bulk(), ['G0'])
    expression = _bulk_frame().T.reset_index(names='gene')
    metadata = pd.DataFrame({'sample_id': SAMPLES, 'groups_': GROUPS})
    with pytest.raises(ValueError, match='groupby is required for a bulk table'):
        _quiet(plot_expression_violin, expression, ['G0'], sample_metadata=metadata)


def test_bulk_object_rejects_table_options():
    with pytest.raises(ValueError, match='uses its own obs as sample metadata'):
        _quiet(plot_expression_violin, _bulk(), ['G0'], 'condition',
               sample_metadata=pd.DataFrame({'sample_id': SAMPLES, 'condition': GROUPS}))


def test_single_cell_violin_rejects_bulk_objects():
    obj = _bulk()
    for call in (lambda: prepare_sc_violin(obj, features=['G0'], groupby='condition'),
                 lambda: compare_sc_violin_groups(obj, comparisons=[('B', 'A')]),
                 lambda: plot_sc_violin(obj)):
        with pytest.raises((TypeError, ValueError), match='plot_expression_violin|prepare_bulk_violin'):
            call()


def test_cell_groupby_none_uses_active_identity():
    a = _cells('cluster')
    default = _quiet(plot_expression_violin, a, ['g0', 'g1'], comparisons=[('c1', 'c0')])
    explicit = _quiet(plot_expression_violin, a, ['g0', 'g1'], 'cluster', [('c1', 'c0')])
    pd.testing.assert_frame_equal(default['stats'], explicit['stats'])
    with pytest.raises(ValueError, match='active identity'):
        _quiet(plot_expression_violin, _cells(), ['g0'])


# Spatial annotation_column and library_column -----------------------------------------------

def _gem_object(sample_id='slide', seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(36):
        for j in range(12):
            count = int(rng.poisson(2 + 3 * ((i < 18) == (j < 6))))
            if count:
                rows.append((f'toy{j:02d}', f'Toy{j:02d}', i % 6, i // 6, count))
    with tempfile.TemporaryDirectory(prefix='sctidy-library-record-') as folder:
        path = Path(folder) / 'toy.gem'
        pd.DataFrame(rows, columns=['geneID', 'geneName', 'x', 'y', 'MIDCount']).to_csv(
            path, sep='\t', index=False)
        obj = _quiet(read_stereoseq, path, sample_id=sample_id, bin_size=1,
                     origin='synthetic lattice origin', y_direction='down')
    a = obj.adata
    a.obs['label'] = pd.Categorical(np.where(a.obsm['spatial'][:, 1] < 3, 'u', 'd'))
    return obj


def test_readers_record_the_library_column(tmp_path):
    obj = _gem_object()
    assert obj.adata.uns['sctidy']['spatial']['library_column'] == 'library_id'
    assert recorded_library_column(obj) == 'library_id'
    subset = obj.adata[obj.adata.obs_names[:10]].copy()
    assert recorded_library_column(subset) == 'library_id'
    obj.adata.write_h5ad(tmp_path / 'spatial.h5ad')
    assert recorded_library_column(ad.read_h5ad(tmp_path / 'spatial.h5ad')) == 'library_id'


def test_single_cell_objects_record_no_library_column():
    with pytest.raises(ValueError, match='no library column is recorded'):
        resolve_library_column(_cells(), None, caller='test')
    assert resolve_library_column(_cells(), 'lib', caller='test') == 'lib'
    with pytest.raises(ValueError, match="library_column=None uses the library column recorded"):
        build_spatial_neighbors(_cells(), key_added='x', units='um', k=3)


def test_library_column_default_equals_explicit():
    obj = _gem_object()
    a = obj.adata
    default = _quiet(build_spatial_neighbors, a, key_added='sp', units='lattice', k=4)
    explicit = _quiet(build_spatial_neighbors, a, library_column='library_id', key_added='sp',
                      units='lattice', k=4)
    assert (default.obsp['sp_connectivities'] != explicit.obsp['sp_connectivities']).nnz == 0
    stats = _quiet(spatial_autocorrelation, default, source='layer:counts',
                   graph_key='sp_connectivities', features=['Toy00'], n_permutations=9,
                   random_seed=1)
    stats_x = _quiet(spatial_autocorrelation, default, source='layer:counts',
                     graph_key='sp_connectivities', library_column='library_id',
                     features=['Toy00'], n_permutations=9, random_seed=1)
    pd.testing.assert_frame_equal(stats, stats_x)


def test_annotation_column_none_uses_active_identity():
    obj = _gem_object()
    a = _quiet(build_spatial_neighbors, obj.adata, key_added='sp', units='lattice', k=4)
    a = set_idents(a, 'label')
    default = summarize_spatial_neighborhoods(a, graph_key='sp_connectivities')
    explicit = summarize_spatial_neighborhoods(a, graph_key='sp_connectivities',
                                               library_column='library_id', annotation_column='label')
    assert default.keys() == explicit.keys()
    for key in default:
        pd.testing.assert_frame_equal(default[key], explicit[key])
    enrich = _quiet(spatial_neighborhood_enrichment, a, graph_key='sp_connectivities',
                    n_permutations=19, random_seed=3)
    enrich_x = _quiet(spatial_neighborhood_enrichment, a, graph_key='sp_connectivities',
                      library_column='library_id', annotation_column='label',
                      n_permutations=19, random_seed=3)
    pd.testing.assert_frame_equal(enrich, enrich_x)
    no_idents = _gem_object().adata
    no_idents = _quiet(build_spatial_neighbors, no_idents, key_added='sp', units='lattice', k=4)
    with pytest.raises(ValueError, match='annotation_column'):
        summarize_spatial_neighborhoods(no_idents, graph_key='sp_connectivities')


def test_library_record_survives_merge_and_is_pruned_by_split():
    from sctidy.qc.sample_split import split_by_sample
    merged = _quiet(_merge_samples, {'s1': _gem_object('s1'), 's2': _gem_object('s2', seed=8)},
                    'sample_id')
    assert recorded_library_column(merged) == 'library_id'
    assert set(merged.obs['library_id']) == {'s1', 's2'}
    parts = _quiet(split_by_sample, merged, sample_column='sample_id')
    assert all(recorded_library_column(part) == 'library_id' for part in parts)
    kept = _quiet(split_by_sample, merged, sample_column='sample_id',
                  keep_metadata_columns=['sample_id'])
    assert all(recorded_library_column(part) is None for part in kept)
    # The parent keeps its record.
    assert merged.uns['sctidy']['spatial']['library_column'] == 'library_id'


def test_merge_without_a_shared_record_records_none():
    one = _gem_object('s1').adata
    other = _gem_object('s2', seed=8).adata
    del other.uns['sctidy']['spatial']
    merged = _quiet(_merge_samples, {'s1': one, 's2': other}, 'sample_id')
    assert recorded_library_column(merged) is None


# Bulk DE species ----------------------------------------------------------------------------

def test_bulk_de_tables_carry_the_species():
    from sctidy.stats.bulk_deseq2 import run_bulk_deseq2
    from sctidy.stats.bulk_limma import run_bulk_limma, run_bulk_limma_expression
    from sctidy.stats.overrepresentation import run_overrepresentation_analysis
    obj = _bulk(species='human')
    limma = _quiet(run_bulk_limma, obj, comparisons=['B - A'], condition='condition',
                   biological_unit='donor')
    deseq = _quiet(run_bulk_deseq2, obj, comparisons=['B - A'], condition='condition',
                   biological_unit='donor')
    expression = _quiet(run_bulk_limma_expression, _bulk('tpm', species='mouse'),
                        comparisons=['B - A'], groupby='condition', log_transform=True)
    assert [t.attrs.get('species') for t in limma['df'].values()] == ['human']
    assert [t.attrs.get('species') for t in deseq['df'].values()] == ['human']
    assert [t.attrs.get('species') for t in expression['df'].values()] == ['mouse']
    frame = _quiet(run_bulk_limma, _bulk_frame().T,
                   pd.DataFrame({'condition': GROUPS, 'donor': SAMPLES}, index=SAMPLES),
                   ['B - A'], condition='condition', biological_unit='donor')
    assert 'species' not in frame['df']['B - A'].attrs
    # ORA reads the recorded species: a contradicting explicit species raises.
    with pytest.raises(ValueError, match="recorded as 'human'"):
        run_overrepresentation_analysis(limma['df']['B - A'], species='mouse')
