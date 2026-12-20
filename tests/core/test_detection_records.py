"""Synthetic regressions for records shared across import, integration and analysis."""
import numpy as np
from scipy import sparse
import pandas as pd
import anndata as ad
import pytest
from sctidy.core.tidy_object import sctidy_object
from sctidy.core.verbs import col, row_contains
from sctidy.core.column_names import standardize_column_names
from sctidy.io.object_io import load_samples, read_sc_object
from sctidy.qc.sample_split import subtract_cells_from_samples
from sctidy.qc.metrics import add_qc_metrics
from sctidy.spatial.analysis import build_spatial_neighbors
from sctidy.stats.sample_analysis import aggregate_pseudobulk
from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins
from sctidy.workflows.samples_workflow import run_samples_integration, set_species, get_species
from tests.core.test_source_auto_resolution import _loaded
from tests.core.test_spatial_bulk_record_defaults import _gem_object
from tests.core.test_artifact_record_defaults import _graph, _pca, _dpt, PT


def toy(n=30):
    obs = pd.DataFrame({'sample_id': 's1', 'assay': "10x 3' v3"}, index=[f'c{i}' for i in range(n)])
    return ad.AnnData(np.full((n, 3), 2.), obs=obs, var=pd.DataFrame(index=['MT-X', 'ACTB', 'Y']))


def read(a, *, species='human', qc=True):
    return load_samples(a, platform='auto', min_cells=0, min_features=0, species=species,
                        add_qc_metrics=qc, return_type='anndata')['s1']


def test_control_valid_sample():
    a = read(toy())
    assert a.uns['sctidy']['import']['platform'] == '10x_chromium'
    assert get_species(a) == 'human' and a.X.sum() == 180


def test_pandas_row_filter_hint_preserves_label_filter():
    go = pd.DataFrame({'term_description': ['kidney development', 'heart', None, 'Kidney']})
    condition = row_contains(col.term_description, 'kidney')
    assert go.f_filter(condition).index.tolist() == [0, 3]
    pd.testing.assert_frame_equal(go.filter(['term_description']), go)
    with pytest.raises(TypeError, match='f_filter'):
        go.filter(condition)


@pytest.mark.parametrize('i', [0, 2000])
@pytest.mark.parametrize('storage', [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_noninteger_anywhere_is_not_counts(i, storage):
    a = toy(2001)
    a.X[i, 0] = 2.5
    a.X = storage(a.X)
    with pytest.raises(ValueError, match='no raw integer counts'):
        read(a, qc=False)


@pytest.mark.parametrize('i', [0, 2000])
def test_fallback_to_valid_x_does_not_depend_on_row_order(i):
    a = toy(2001)
    a.layers['counts'] = a.X.copy()
    a.layers['counts'][i, 0] = 2.5
    a.X[:] = 9
    b = read(a)
    assert b.uns['sctidy']['import']['counts_source'] == 'X' and b.X.sum() == 54027


def test_never_relabel_registered_normalized_as_counts():
    a = toy()
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}}
    with pytest.raises(ValueError, match='log1p_normalized'):
        read(a)


@pytest.mark.parametrize('registered', [True, False])
def test_ambiguous_counts_cannot_depend_on_layer_order(registered):
    a = toy()
    a.layers['counts_A'] = np.full(a.shape, 10.)
    a.layers['counts_B'] = np.full(a.shape, 5.)
    if registered:
        a.uns['sctidy'] = {'sources': {f'layer:{k}': {'kind': 'counts'} for k in a.layers}}
    for key in ('counts_A', 'counts_B'):
        data = a.layers.pop(key)
        a.layers[key] = data
        with pytest.raises(ValueError, match='counts_A|counts_B'):
            read(a)
    if registered:
        a.uns['sctidy']['defaults'] = {'source': 'layer:counts_B'}
        assert read(a).X.sum() == 450
    a.layers['counts'] = a.X.copy()
    if registered:
        a.uns['sctidy']['sources']['layer:counts'] = {'kind': 'counts'}
    assert read(a).X.sum() == 180


def test_non_rna_features_only():
    a = toy()
    a.var['feature_types'] = 'Antibody Capture'
    with pytest.raises(ValueError, match='Gene Expression'):
        read(a)


@pytest.mark.parametrize('assay', [None, pd.NA, '  '])
def test_auto_platform_requires_assay_value(assay):
    a = toy()
    a.obs['assay'] = assay
    with pytest.raises(ValueError, match='assay'):
        read(a)


@pytest.mark.parametrize('kind', ['anndata', 'object', 'h5ad'])
def test_recorded_species_honored(kind, tmp_path):
    a = set_species(toy(), 'mouse')
    if kind == 'object':
        a = sctidy_object(a)
    if kind == 'h5ad':
        path = tmp_path / 'recorded.h5ad'
        a.write_h5ad(path)
        a = path
    assert get_species(read(a, species=None, qc=False)) == 'mouse'


def test_conflicting_species_rejected():
    with pytest.raises(ValueError, match='species'):
        read(set_species(toy(), 'mouse'), species='human')


@pytest.mark.parametrize('rebuild', [False, True])
def test_rebuild_keeps_species(rebuild):
    a = _loaded()
    sub = a[:1].copy()
    sub.obs_names = ['s1_c0']
    b = subtract_cells_from_samples({'s1': a}, sub, rebuild_from_counts=rebuild)['samples']['s1']
    assert get_species(b) == 'human'
    assert add_qc_metrics(b).shape == (89, 60)


@pytest.mark.parametrize('n', [1, 2])
def test_integrate_then_pseudobulk(n):
    samples = {f's{i+1}': _loaded(seed=i) for i in range(n)}
    for name, a in samples.items():
        a.obs['sample_id'] = name
    a = run_samples_integration(samples, n_top_genes=30, run_cell_cycle=False)
    kwargs = dict(sample_column='sample_id', groupby='cl')
    ref = aggregate_pseudobulk(a, source='layer:counts', **kwargs)
    assert ref.X.sum() == a.layers['counts'].sum()
    auto = aggregate_pseudobulk(a, **kwargs)
    np.testing.assert_array_equal(ref.X.toarray(), auto.X.toarray())


def test_integration_does_not_promote_conflicting_explicit_source():
    samples = {'s1': _loaded(), 's2': _loaded(seed=1)}
    samples['s2'].uns['sctidy']['sources']['X']['kind'] = 'log1p_normalized'
    out = run_samples_integration(samples, source='X', n_top_genes=30)
    assert 'X' not in out.uns['sctidy']['sources']
    assert samples['s1'].uns['sctidy']['sources']['X']['kind'] == 'counts'


def test_integration_cannot_overwrite_its_input_counts_with_scaled_data():
    a = _loaded()
    a.layers['scaled'] = a.layers['counts'].copy()
    with pytest.raises(ValueError, match='scaled'):
        run_samples_integration(a, source='layer:scaled', overwrite=True, n_top_genes=30)


@pytest.fixture(scope='module')
def slides():
    data = {s: set_species(_gem_object(s, seed=seed), 'human') for s, seed in [('s1', 7), ('s2', 9)]}
    a = run_samples_integration(data, n_top_genes=10, run_cell_cycle=False, route='scanpy')
    return a if isinstance(a, sctidy_object) else sctidy_object(a)


def cross_edges(obj, col=None):
    a = build_spatial_neighbors(obj, units='lattice', k=4, key_added='kn', library_column=col).adata
    r, c = a.obsp['kn_connectivities'].nonzero()
    slide = a.obs['sample_id'].to_numpy()
    return int(sum(slide[r] != slide[c]) // 2)


def test_control_slide_graph(slides):
    assert cross_edges(slides) == 0


def test_renamed_library_before_merging_repeated_ids():
    from sctidy.workflows.samples_workflow import _merge_samples
    data = {s: _gem_object('slide', seed=seed).rename({'library_id': 'section'})
            for s, seed in [('s1', 7), ('s2', 9)]}
    merged = _merge_samples(data, 'sample_id')
    assert set(merged.obs['section']) == set(merged.uns['spatial'])
    assert cross_edges(sctidy_object(merged)) == 0


def test_swapped_library_names(slides):
    swapped = slides.rename({'library_id': 'label', 'label': 'library_id'})
    assert cross_edges(swapped, 'label') == 0
    assert cross_edges(swapped) == 0


def test_rename_library(slides):
    renamed = slides.rename({'library_id': 'slide'})
    assert cross_edges(renamed, 'slide') == 0
    assert cross_edges(renamed) == 0


def test_standardize_library(slides):
    renamed = slides.rename({'library_id': 'slide.id'})
    standardized = standardize_column_names(renamed)
    assert standardized.adata.uns['sctidy']['spatial']['library_column'] == 'slide_id'
    assert cross_edges(standardized) == 0
    assert slides.adata.uns['sctidy']['spatial']['library_column'] == 'library_id'


def test_drop_library(slides):
    dropped = slides.select(drop=['library_id'])
    assert 'library_column' not in dropped.adata.uns['sctidy'].get('spatial', {})
    reused = dropped.mutate(library_id=lambda frame: frame['label'])
    with pytest.raises(ValueError, match='library_column'):
        cross_edges(reused)


@pytest.mark.parametrize('roundtrip', [False, True])
def test_follow_pseudotime_column(tmp_path, roundtrip):
    obj = sctidy_object(_dpt(_graph(_pca()))).rename({PT: 'time.pt'})
    options = dict(groupby='cluster', bin_candidates=[2, 3], min_cells_candidates=[5])
    expected = select_pseudotime_composition_bins(obj, **options)
    if roundtrip:
        path = tmp_path / 'test.h5ad'
        obj.write_h5ad(path)
        obj = read_sc_object(path)
    else:
        obj = standardize_column_names(obj)
    explicit = select_pseudotime_composition_bins(obj, pseudotime_column='time_pt', **options)
    pd.testing.assert_frame_equal(explicit['bin_table'], expected['bin_table'])
    auto = select_pseudotime_composition_bins(obj, **options)
    pd.testing.assert_frame_equal(auto['bin_table'], expected['bin_table'])
