"""annotate_subclusters_by_similarity / annotate_celltype_subclusters with reference bundles."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import sctidy
from sctidy.core.tidy_object import sctidy_object
from sctidy.io.reference_io import read_reference

GENES = [f'G{i}' for i in range(30)]
MARKERS = {'R1': list(range(0, 5)), 'R2': list(range(5, 10)), 'R3': list(range(10, 15))}


def _profile(state, scale=1.0):
    profile = {}
    for name, idx in MARKERS.items():
        for gene in GENES:
            j = int(gene[1:])
            profile[gene] = (400 if (name == state and j in idx) else 5) * scale
    for gene in GENES:
        j = int(gene[1:])
        if j >= 15:
            profile[gene] = 20 * scale
    return profile


def _counts(profiles, seed):
    rng = np.random.default_rng(seed)
    matrix = np.zeros((len(profiles), len(GENES)), dtype=np.float32)
    for i, profile in enumerate(profiles):
        for j, gene in enumerate(GENES):
            matrix[i, j] = rng.poisson(max(profile[gene], 0.5))
    return matrix


@pytest.fixture
def reference():
    rows, profiles = [], []
    for state in ('R1', 'R2', 'R3'):
        for dataset in ('D1', 'D2'):
            rows.append({'cell_type': state, 'dataset': dataset, 'n_cells': 50})
            profiles.append(_profile(state))
    matrix = _counts(profiles, 11)
    ref = ad.AnnData(sparse.csr_matrix(matrix))
    ref.obs = pd.DataFrame(rows)
    ref.var_names = GENES
    return ref


@pytest.fixture
def query():
    rows, profiles = [], []
    for sample in ('s1', 's2'):
        for _ in range(15):
            rows.append({'sample': sample, 'celltype': 'T1'})
            profiles.append(_profile('R1', scale=0.5))
        for _ in range(15):
            rows.append({'sample': sample, 'celltype': 'T1'})
            profiles.append(_profile('R2', scale=0.5))
        for _ in range(30):
            rows.append({'sample': sample, 'celltype': 'Other'})
            profiles.append(_profile('R3', scale=0.5))
    counts = _counts(profiles, 13)
    data = ad.AnnData(sparse.csr_matrix(np.log1p(counts)))
    data.obs = pd.DataFrame(rows, index=[f'c{i}' for i in range(len(rows))])
    data.var_names = GENES
    data.layers['counts'] = sparse.csr_matrix(counts)
    data.uns['sctidy'] = {'species': 'human',
                          'sources': {'layer:counts': {'kind': 'counts'}}}
    return data


ARGS = dict(groupby='celltype', groups=['T1'], resolutions=[0.3, 0.5, 0.8],
            source='layer:counts', route='scanpy', n_top_genes=20, dims=5,
            min_query_cells=1, min_reference_cells=1, min_datasets=1, min_agree=0.0,
            random_seed=7, batch_column='sample')
CT_ARGS = {key: value for key, value in ARGS.items() if key != 'groups'}


def _adata(obj):
    return obj.adata if isinstance(obj, sctidy_object) else obj


def _column(obj, name):
    return _adata(obj).obs[name]


def test_subclusters_bundle_supplies_support(query, reference):
    bundle = read_reference(reference)
    assert list(bundle) == ['reference', 'support']
    assert list(bundle['support'].columns) == ['n_units', 'n_datasets', 'n_cells']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        via_bundle = sctidy.annotate_subclusters_by_similarity(
            query, reference=bundle, **ARGS)
        explicit = sctidy.annotate_subclusters_by_similarity(
            query, reference=bundle['reference'], support=bundle['support'],
            reference_source='X', **ARGS)
    for column in ('T1_state', 'T1_state_subcluster', 'T1_state_score'):
        pd.testing.assert_series_equal(_column(via_bundle, column),
                                       _column(explicit, column))
    record = _adata(via_bundle).uns['sctidy']['subcluster_annotation']
    expected = _adata(explicit).uns['sctidy']['subcluster_annotation']
    pd.testing.assert_frame_equal(record['similarity'], expected['similarity'])
    for column in record['annotations']:
        pd.testing.assert_frame_equal(record['annotations'][column],
                                      expected['annotations'][column])
    # the bundle's support is used without an explicit dataset_column
    assert record['parameters']['dataset_column'] is None
    assert set(record['annotations'][record['selected_column']]['call_n_datasets']) == {2}


def test_celltype_subclusters_bundle_supplies_support(query, reference):
    bundle = read_reference(reference)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        via_bundle = sctidy.annotate_celltype_subclusters(
            query, celltypes=['T1', 'Other'], reference=bundle, **CT_ARGS)
        explicit = sctidy.annotate_celltype_subclusters(
            query, celltypes=['T1', 'Other'], reference=bundle['reference'],
            support=bundle['support'], reference_source='X', **CT_ARGS)
    assert list(via_bundle) == list(explicit)
    for celltype in ('T1', 'Other'):
        pd.testing.assert_frame_equal(via_bundle[celltype].adata.obs,
                                      explicit[celltype].adata.obs)
    assert 'read_reference' in sctidy.__all__ and callable(sctidy.read_reference)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert via_bundle['summary']['n_clusters'].tolist() == \
            explicit['summary']['n_clusters'].tolist()


def test_plain_reference_without_support_raises(query, reference):
    with pytest.raises(ValueError, match='support'):
        sctidy.annotate_subclusters_by_similarity(query, reference=reference, **ARGS)
    with pytest.raises(ValueError, match='support'):
        sctidy.annotate_celltype_subclusters(query, celltypes=['T1'], reference=reference,
                                              **CT_ARGS)
    with pytest.raises(ValueError, match='reference'):
        sctidy.annotate_subclusters_by_similarity(query, reference={}, support=pd.DataFrame(),
                                                   **ARGS)


def test_summary_support_without_n_datasets_uses_datasets_ge20(query, reference):
    summary = pd.DataFrame({'cell_type': ['R1', 'R2', 'R3'], 'confidence': ['high'] * 3,
                            'datasets_ge20': [4, 3, 2], 'n_units': [2, 2, 2],
                            'n_cells': [100, 100, 100]})
    bundle = read_reference(reference, summary=summary)
    assert list(bundle['support'].columns) == ['label_confidence', 'datasets_ge20', 'n_units',
                                               'n_cells']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = sctidy.annotate_subclusters_by_similarity(query, reference=bundle, **ARGS)
    record = _adata(out).uns['sctidy']['subcluster_annotation']
    annotations = record['annotations'][record['selected_column']]
    assert set(annotations['call_n_datasets']) <= {2, 3, 4}
    strong = annotations[annotations['call_confidence'] == 'strong']
    assert (strong['call_n_datasets'] >= 1).all()
