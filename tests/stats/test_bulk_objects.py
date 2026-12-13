"""Bulk objects: reading/creating, value_type validation, verbs, single-cell
guards and bulk limma entries that accept bulk objects."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core import verbs as tv
from sctidy.stats.bulk_limma import run_bulk_limma, run_bulk_limma_design, run_bulk_limma_expression
from sctidy.io.object_io import create_sc_object, read_sc_object
from sctidy.core.tidy_object import sctidy_object


def counts_table(n_genes=120, seed=3):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(30, 400, n_genes)[:, None] * np.ones(6)[None, :]
    mu[:15, 3:] *= 4
    values = rng.negative_binomial(35, 35 / (35 + mu))
    return pd.DataFrame(values, index=[f'g{i}' for i in range(n_genes)],
                        columns=[f's{i}' for i in range(6)])


def sample_table():
    return pd.DataFrame({'group': ['A'] * 3 + ['B'] * 3, 'unit': [f'u{i}' for i in range(6)]},
                        index=[f's{i}' for i in range(6)])


def write_genes_by_samples(path, frame, sep=','):
    frame.rename_axis('gene_id').reset_index().to_csv(path, sep=sep, index=False)
    return path


def test_read_bulk_genes_by_samples_and_samples_by_genes(tmp_path):
    counts = counts_table()
    obj = read_sc_object(write_genes_by_samples(tmp_path / 'c.csv', counts), platform='bulk',
                         value_type='counts', samples=sample_table().iloc[::-1])
    a = obj.adata
    assert a.shape == (6, 120) and a.obs_names.tolist() == counts.columns.tolist()
    assert a.obs['group'].tolist() == ['A'] * 3 + ['B'] * 3
    np.testing.assert_array_equal(a.X, counts.T.to_numpy())
    np.testing.assert_array_equal(a.layers['counts'], counts.T.to_numpy())
    record = a.uns['sctidy']
    assert (record['data_type'], record['value_type']) == ('bulk', 'counts')
    assert record['defaults']['source'] == 'layer:counts'
    transposed = tmp_path / 't.tsv'
    counts.T.rename_axis('sample').reset_index().to_csv(transposed, sep='\t', index=False)
    other = read_sc_object(transposed, platform='bulk', value_type='counts',
                           orientation='samples_by_genes')
    np.testing.assert_array_equal(other.adata.X, a.X)
    assert other.adata.var_names.tolist() == a.var_names.tolist()


def test_read_bulk_gene_column_and_annotations(tmp_path):
    counts = counts_table(10)
    table = counts.rename_axis('gene_id').reset_index()
    table.insert(1, 'symbol', [f'S{i}' for i in range(10)])
    path = tmp_path / 'annotated.csv'
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"non-numeric value columns \['symbol'\].*gene_column"):
        read_sc_object(path, platform='bulk', value_type='counts')
    obj = read_sc_object(path, platform='bulk', value_type='counts', gene_column='gene_id')
    assert obj.adata.var['symbol'].tolist() == [f'S{i}' for i in range(10)]
    assert obj.adata.var_names.tolist() == counts.index.tolist()
    with pytest.raises(ValueError, match='gene_column applies only'):
        read_sc_object(path, platform='bulk', value_type='counts', gene_column='gene_id',
                       orientation='samples_by_genes')


def test_read_bulk_validation(tmp_path):
    counts = counts_table(8)
    path = write_genes_by_samples(tmp_path / 'c.csv', counts)
    with pytest.raises(ValueError, match='requires value_type'):
        read_sc_object(path, platform='bulk')
    with pytest.raises(ValueError, match='value_type must be one of'):
        read_sc_object(path, platform='bulk', value_type='cpm')
    wrong = sample_table().rename(index={'s5': 'x'})
    with pytest.raises(ValueError, match=r"missing from samples: \['s5'\]; not in the matrix: \['x'\]"):
        read_sc_object(path, platform='bulk', value_type='counts', samples=wrong)
    duplicated = counts.copy()
    duplicated.index = ['g0'] * 2 + list(duplicated.index[2:])
    with pytest.raises(ValueError, match=r"duplicate gene IDs: \['g0'\]"):
        read_sc_object(write_genes_by_samples(tmp_path / 'd.csv', duplicated), platform='bulk',
                       value_type='counts')
    header = tmp_path / 'h.csv'
    header.write_text('gene,s0,s0\ng1,1,2\n')
    with pytest.raises(ValueError, match='duplicate column headers'):
        read_sc_object(header, platform='bulk', value_type='counts')
    fractional = counts.astype(float)
    fractional.iloc[0, 0] = 1.5
    fpath = write_genes_by_samples(tmp_path / 'f.csv', fractional)
    with pytest.raises(ValueError, match='non-negative integers'):
        read_sc_object(fpath, platform='bulk', value_type='counts')
    tpm = read_sc_object(fpath, platform='bulk', value_type='tpm')
    assert tpm.adata.uns['sctidy']['value_type'] == 'tpm' and 'counts' not in tpm.adata.layers
    negative = counts.astype(float) - 100
    npath = write_genes_by_samples(tmp_path / 'n.csv', negative)
    with pytest.raises(ValueError, match='non-negative'):
        read_sc_object(npath, platform='bulk', value_type='fpkm')
    assert read_sc_object(npath, platform='bulk', value_type='log_expression').adata.X.min() < 0
    with pytest.raises(ValueError, match=r"\['assay'\] apply only to single-cell"):
        read_sc_object(path, platform='bulk', value_type='counts', assay='RNA')
    with pytest.raises(ValueError, match=r"\['value_type'\] apply only to platform='bulk'"):
        read_sc_object(path, value_type='counts', orientation='features_by_cells')


def test_bulk_duplicate_coordinates():
    from scipy import sparse
    x = sparse.csr_matrix((np.array([150, 150], dtype=np.uint8), [0, 0], [0, 2]), shape=(1, 1))
    a = create_sc_object(x, data_type='bulk', value_type='counts', obs_ids=['s'], feature_ids=['g']).adata
    assert a.X[0, 0] == a.layers['counts'][0, 0] == 300
    assert x.data.tolist() == [150, 150]


@pytest.mark.parametrize('bad', [None, pd.NA, np.nan, '  '])
@pytest.mark.parametrize('axis', ['obs_ids', 'feature_ids'])
def test_bulk_missing_axis_ids(bad, axis):
    ids = dict(obs_ids=['s'], feature_ids=['g'])
    ids[axis] = [bad]
    with pytest.raises(ValueError, match='IDs'):
        create_sc_object(np.ones((1, 1)), data_type='bulk', value_type='counts', **ids)


def test_create_bulk_object_and_single_cell_value_type():
    counts = counts_table(20)
    obj = create_sc_object(counts.T, obs=sample_table(), data_type='bulk', value_type='counts')
    assert obj.adata.uns['sctidy']['data_type'] == 'bulk'
    with pytest.raises(ValueError, match='requires value_type'):
        create_sc_object(counts.T, data_type='bulk')
    with pytest.raises(ValueError, match='value_type applies only'):
        create_sc_object(counts.T, value_type='counts')
    dup = counts.T.copy()
    dup.index = ['s0'] * 6
    with pytest.raises(ValueError, match='duplicate sample IDs'):
        create_sc_object(dup, data_type='bulk', value_type='counts')
    with pytest.raises(ValueError, match="missing from samples: \\['s5'\\]"):
        create_sc_object(counts.T, obs=sample_table().iloc[:5], data_type='bulk', value_type='counts')
    arr = create_sc_object(counts.T.to_numpy(), obs_ids=counts.columns, feature_ids=counts.index,
                           data_type='bulk', value_type='tpm')
    assert arr.adata.uns['sctidy']['value_type'] == 'tpm'


def bulk_object():
    return create_sc_object(counts_table().T, obs=sample_table(), data_type='bulk', value_type='counts')


def test_verbs_work_on_bulk_objects():
    obj = bulk_object()
    assert obj.filter('group == "A"').adata.n_obs == 3
    assert obj.mutate(label=lambda d: d['group'] + '_x').meta['label'].iloc[0] == 'A_x'
    assert tv.count(obj, 'group')['n'].tolist() == [3, 3]
    assert obj.select('group').meta.columns.tolist() == ['group']
    assert obj.fetch('g0').shape == (6, 1)


def test_single_cell_only_functions_reject_bulk():
    from sctidy.pp.dimensionality import build_neighbors, run_scanpy_umap
    from sctidy.qc.cell_calling import call_droplet_cells
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    from sctidy.qc.doublets import run_scrublet
    from sctidy.qc.metrics import calculate_qc
    from sctidy.qc.filtering import filter_qc
    from sctidy.trajectory.velocity_analysis import run_velocity
    obj = bulk_object()
    calls = [lambda: calculate_qc(obj, source='layer:counts'), lambda: filter_qc(obj),
             lambda: run_scrublet(obj, source='layer:counts', library_column='group'),
             lambda: build_neighbors(obj.adata, route='scanpy', reduction='pca'),
             lambda: run_scanpy_umap(obj.adata, neighbors_key='neighbors'),
             lambda: run_clustering(obj), lambda: call_droplet_cells(obj, raw_droplets=obj,
                                                                    source='X', library_column='group'),
             lambda: run_velocity(obj), lambda: obj.calculate_qc(source='layer:counts')]
    for call in calls:
        with pytest.raises(ValueError, match='single-cell method and received a bulk object'):
            call()


def test_bulk_limma_accepts_bulk_objects():
    counts, samples = counts_table(), sample_table()
    frames = run_bulk_limma(counts, samples, ['B - A'], condition='group', biological_unit='unit')
    obj = run_bulk_limma(bulk_object(), None, ['B - A'], condition='group', biological_unit='unit')
    pd.testing.assert_frame_equal(frames['df']['B - A'], obj['df']['B - A'])
    tpm = create_sc_object(counts.T.astype(float), obs=sample_table(), data_type='bulk', value_type='tpm')
    with pytest.raises(ValueError, match="value_type='counts'; got 'tpm'"):
        run_bulk_limma(tpm, None, ['B - A'], condition='group', biological_unit='unit')
    with pytest.raises(ValueError, match='raw counts need the TMM/voom path'):
        run_bulk_limma_expression(bulk_object(), None, ['B - A'], groupby='group')
    expression = run_bulk_limma_expression(tpm, None, ['B - A'], groupby='group')
    meta = samples.rename_axis('sample_id').reset_index().rename(columns={'group': 'groups_'})
    reference = run_bulk_limma_expression(counts.astype(float), meta, ['B - A'])
    pd.testing.assert_frame_equal(expression['df']['B - A'], reference['df']['B - A'])
    logged = create_sc_object(np.log2(counts.T + 1.0), obs=sample_table(), data_type='bulk',
                              value_type='log_expression')
    with pytest.raises(ValueError, match='already log scale'):
        run_bulk_limma_expression(logged, None, ['B - A'], groupby='group')
    pd.testing.assert_frame_equal(
        run_bulk_limma_expression(logged, None, ['B - A'], groupby='group',
                                  log_transform=False)['df']['B - A'],
        reference['df']['B - A'])
    with pytest.raises(TypeError, match='bulk sctidy_object'):
        run_bulk_limma(sctidy_object(ad.AnnData(np.ones((2, 2)))), None, ['B - A'],
                       condition='group', biological_unit='unit')


def test_expression_entry_is_identical_to_explicit_design():
    rng = np.random.default_rng(11)
    groups = ['A'] * 3 + ['B'] * 3 + ['C'] * 3
    samples = [f's{i}' for i in range(9)]
    values = pd.DataFrame(rng.gamma(2, 20, (60, 9)), index=[f'g{i}' for i in range(60)], columns=samples)
    values.iloc[:6, 3:6] *= 3
    meta = pd.DataFrame({'sample_id': samples, 'groups_': groups})
    comparisons = ['B - A', '(B + C)/2 - A']
    expression = run_bulk_limma_expression(values, meta, comparisons, label_log2_fc_up=1)
    design = pd.DataFrame({g: [float(x == g) for x in groups] for g in 'ABC'}, index=samples)
    contrasts = pd.DataFrame({'B - A': [-1., 1., 0.], '(B + C)/2 - A': [-1., .5, .5]}, index=list('ABC'))
    explicit = run_bulk_limma_design(values, design, contrasts, log_transform=True, label_log2_fc_up=1)
    for name in comparisons:
        pd.testing.assert_frame_equal(expression['df'][name], explicit['df'][name], check_exact=True)
    pd.testing.assert_frame_equal(expression['coefficients'], explicit['coefficients'], check_exact=True)
    pd.testing.assert_frame_equal(expression['design'], explicit['design'])
    assert expression['provenance']['transform'] == 'log2(x+1)'


def test_pseudobulk_output_is_marked_bulk_counts():
    from scipy import sparse
    from sctidy.stats.sample_analysis import aggregate_pseudobulk
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'sample': np.repeat(['p1', 'p2', 'p3', 'p4'], 10),
                        'celltype': np.tile(['T', 'B'], 20)}, index=[f'c{i}' for i in range(40)])
    a = ad.AnnData(sparse.csr_matrix(rng.poisson(3, (40, 30)).astype(float)), obs=obs)
    a.layers['counts'] = a.X.copy()
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}, 'defaults': {'source': 'layer:counts'}}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pb = aggregate_pseudobulk(a, sample_column='sample', groupby='celltype', source='layer:counts')
    pb = getattr(pb, 'adata', pb)
    assert (pb.uns['sctidy']['data_type'], pb.uns['sctidy']['value_type']) == ('bulk', 'counts')
    from sctidy.qc.metrics import calculate_qc
    with pytest.raises(ValueError, match='bulk object'):
        calculate_qc(pb, source='layer:counts')


def test_bulk_object_does_not_alias_the_input():
    counts = counts_table(20).T.astype(float)
    obj = create_sc_object(counts, obs=sample_table(), data_type='bulk', value_type='counts')
    obj.adata.X[0, 0] = -99.0
    assert counts.iloc[0, 0] != -99.0
    values = counts.to_numpy(copy=True)
    arr = create_sc_object(values, obs_ids=counts.index, feature_ids=counts.columns,
                           data_type='bulk', value_type='tpm')
    arr.adata.X[0, 0] = -99.0
    assert values[0, 0] != -99.0
