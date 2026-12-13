"""remove_ambient_rna: per-sample SoupX workflow on one object or a sctidy_dict (synthetic data)."""
import gzip
import shutil
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

import sctidy as st
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object

N_TYPES, PER_TYPE, N_EMPTY, N_MARKERS = 6, 60, 2000, 20


def _sample(seed, rho, n_genes=800, marker_level=4e-3):
    """Six cell types with 20 private markers each, as fixture R2 of the SoupX oracle
    (tests/fixtures/soupx_oracle/soupx_fixtures.py), smaller; plus empty droplets."""
    rng = np.random.default_rng(seed)
    genes = [f'G{i:04d}' for i in range(n_genes - 4)] + ['MT-A', 'MT-B', 'RPS1', 'HBA1']
    base = rng.lognormal(0.0, 3.0, n_genes)
    markers = np.arange(N_TYPES * N_MARKERS).reshape(N_TYPES, N_MARKERS)
    base[markers.ravel()] = 0.0
    base /= base.sum()
    programs = np.empty((N_TYPES, n_genes))
    for t in range(N_TYPES):
        p = base * (1 - N_MARKERS * marker_level)
        p[markers[t]] = marker_level
        programs[t] = p / p.sum()
    soup = programs.mean(axis=0)
    rows = []
    for t in range(N_TYPES):
        totals = rng.integers(1000, 5001, PER_TYPE).astype(float)
        mu = (1 - rho) * totals[:, None] * programs[t] + rho * totals[:, None] * soup
        rows.append(rng.poisson(mu))
    n_cells = N_TYPES * PER_TYPE
    rows.append(np.vstack([rng.multinomial(t, soup) for t in rng.integers(1, 51, N_EMPTY)]))
    matrix = sparse.csr_matrix(np.vstack(rows).astype(np.int64))
    barcodes = [f'S{seed}C{i:06d}-1' for i in range(matrix.shape[0])]
    return genes, matrix, barcodes, n_cells


def _write_10x(directory, genes, matrix, barcodes):
    directory.mkdir(parents=True)
    with gzip.open(directory / 'matrix.mtx.gz', 'wb') as handle:
        io.mmwrite(handle, sparse.csr_matrix(matrix.T))
    pd.DataFrame({'id': [f'ENSG{i:05d}' for i in range(len(genes))], 'symbol': genes,
                  'type': 'Gene Expression'}).to_csv(directory / 'features.tsv.gz', sep='\t',
                                                     header=False, index=False)
    pd.Series(barcodes).to_csv(directory / 'barcodes.tsv.gz', sep='\t', header=False, index=False)


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp('ambient')
    truth = {}
    for name, seed, rho in (('S1', 1, 0.05), ('S2', 2, 0.15)):
        genes, matrix, barcodes, n_cells = _sample(seed, rho)
        _write_10x(root / name / 'raw', genes, matrix, barcodes)
        _write_10x(root / name / 'filtered', genes, matrix[:n_cells], barcodes[:n_cells])
        truth[name] = rho
    return root, truth


def _samples(root):
    return st.load_samples({k: root / k / 'filtered' for k in ('S1', 'S2')}, platform='10x_chromium',
                           min_cells=0, min_features=0)


@pytest.fixture(scope='module')
def corrected(runs):
    root, _ = runs
    samples = _samples(root)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        out = st.remove_ambient_rna(samples, str(root / '{sample}' / 'raw'))
    return samples, out


def test_dict_input_returns_dict_with_per_sample_estimates(runs, corrected):
    _, truth = runs
    samples, out = corrected
    assert type(out) is sctidy_dict and list(out) == ['S1', 'S2']
    for name, obj in out.items():
        assert type(obj) is sctidy_object
        record = obj.uns['sctidy']['ambient_rna']
        assert record['estimated'] and record['clusters'] == 'quick_clustering'
        assert record['n_clusters'] == N_TYPES
        assert record['rho_low'] <= truth[name] <= record['rho_high']
        # The SoupX estimator is biased low at higher rho (docs/AMBIENT_RNA.md, R2 cap1:
        # SoupX .123 for truth .15); on this small fixture the bias is larger, so the
        # point check is tight only at low rho and one-sided otherwise.
        if truth[name] <= 0.05:
            assert abs(record['rho'] - truth[name]) < 0.03
        else:
            assert 0.5 * truth[name] < record['rho'] < truth[name] + 0.03
        assert record['removed_fraction'] == pytest.approx(record['rho'], abs=0.01)
        # rho is one value per sample: kept in the record, not repeated in obs
        assert 'ambient_rho' not in obj.obs
        frac = obj.obs['ambient_removed_fraction'].to_numpy()
        assert np.all((frac >= 0) & (frac < 1)) and np.unique(frac).size > 1
        before = np.asarray(samples[name].layers['counts'].sum(axis=1), dtype=float).ravel()
        assert np.average(frac, weights=before) == pytest.approx(record['removed_fraction'], rel=1e-9)
        assert obj.n_obs == samples[name].n_obs                    # counts corrected, no cell filtering
    assert out['S1'].uns['sctidy']['ambient_rna']['rho'] < out['S2'].uns['sctidy']['ambient_rna']['rho']


def test_dict_method_equals_function(runs, corrected):
    root, _ = runs
    samples, out = corrected
    fresh = _samples(root)
    assert isinstance(fresh, sctidy_dict)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        got = fresh.remove_ambient_rna(str(root / '{sample}' / 'raw'))
    assert type(got) is sctidy_dict and list(got) == list(out)
    for name in out:
        assert type(got[name]) is sctidy_object
        assert (got[name].layers['counts'] != out[name].layers['counts']).nnz == 0
        assert got[name].uns['sctidy']['ambient_rna']['rho'] == out[name].uns['sctidy']['ambient_rna']['rho']
        assert 'ambient_rna' not in fresh[name].uns['sctidy']      # the dict is not modified


def test_raw_dict_from_find_and_load_samples(runs, corrected):
    root, _ = runs
    _, out = corrected
    for name in ('S1', 'S2'):                       # Cell Ranger layout: <sample>/outs/<kind>_...
        outs = root / 'cellranger' / name / 'outs'
        outs.mkdir(parents=True, exist_ok=True)
        for kind in ('raw', 'filtered'):
            target = outs / f'{kind}_feature_bc_matrix'
            if not target.exists():
                shutil.copytree(root / name / kind, target)
    runs_dir = root / 'cellranger'
    samples = st.load_samples(st.find_sample_paths(runs_dir, platform='10x_chromium'),
                              platform='10x_chromium', min_cells=0, min_features=0)
    raw = st.load_samples(st.find_sample_paths(runs_dir, platform='10x_chromium', matrix='raw'),
                          platform='10x_chromium', matrix='raw')
    assert type(raw) is sctidy_dict and list(raw) == ['S1', 'S2']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        got = samples.remove_ambient_rna(raw)
    for name in out:
        assert (got[name].layers['counts'] != out[name].layers['counts']).nnz == 0
        record = got[name].uns['sctidy']['ambient_rna']
        assert record['rho'] == out[name].uns['sctidy']['ambient_rna']['rho']
        assert record['raw'].endswith('raw_feature_bc_matrix')
    # a run directory works as a path
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        by_run = st.remove_ambient_rna(samples, {k: runs_dir / k for k in samples})
    for name in out:
        assert (by_run[name].layers['counts'] != out[name].layers['counts']).nnz == 0
        assert by_run[name].uns['sctidy']['ambient_rna']['raw'].endswith('raw_feature_bc_matrix')
    with pytest.raises(ValueError, match='load_samples'):              # no hidden raw lookup
        samples.remove_ambient_rna('auto')
    with pytest.raises(ValueError, match='filtered .called-cell. matrix'):
        samples.remove_ambient_rna(samples, contamination=0.1)
    cut = st.load_samples(st.find_sample_paths(runs_dir, platform='10x_chromium', matrix='raw'),
                          platform='10x_chromium', matrix='raw')
    cut['S1'].adata.uns['sctidy']['import']['min_features'] = 200   # as if read with filtering
    with pytest.raises(ValueError, match='min_features=200'):
        samples.remove_ambient_rna(cut, contamination=0.1)


def test_dict_method_signature_matches_function():
    import inspect
    from sctidy.workflows.ambient_workflow import remove_ambient_rna
    base = dict(inspect.signature(remove_ambient_rna).parameters)
    base.pop('data')
    params = dict(inspect.signature(sctidy_dict.remove_ambient_rna).parameters)
    params.pop('self')
    assert list(params) == list(base)
    assert {k: (p.kind, p.default) for k, p in params.items()} == \
        {k: (p.kind, p.default) for k, p in base.items()}


def test_mixed_matrix_comparison_checks_last_block_without_full_expansion(monkeypatch):
    from sctidy.workflows.ambient_workflow import _same_matrix
    dense = np.zeros((1025, 1024), dtype=np.float64)
    dense[-1, -1] = 2
    matrix = sparse.csr_matrix(dense)
    original = sparse.csr_matrix.toarray

    def bounded(block, *args, **kwargs):
        assert block.shape[0] < dense.shape[0]
        return original(block, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, 'toarray', bounded)
    assert _same_matrix(matrix, dense)
    assert _same_matrix(dense, matrix.tocsc())
    dense[-1, -1] = 1
    assert not _same_matrix(matrix, dense)


def test_counts_are_replaced_consistently_and_inputs_untouched(runs, corrected):
    root, _ = runs
    samples, out = corrected
    fresh = _samples(root)
    for name, obj in out.items():
        before = fresh[name].layers['counts']
        after = obj.layers['counts']
        assert sparse.issparse(after) and after.dtype == before.dtype
        assert (after != np.round(after)).nnz == 0 and (after > before).nnz == 0
        assert (obj.adata.X != after).nnz == 0                       # X held the counts too
        assert obj.uns['sctidy']['ambient_rna']['replaced'] == ["layers['counts']", 'X']
        np.testing.assert_allclose(obj.obs['nCount_RNA'], np.asarray(after.sum(axis=1)).ravel())
        np.testing.assert_array_equal(obj.obs['nFeature_RNA'], np.diff(sparse.csr_matrix(after).indptr))
        assert (obj.obs['pct_mt'] != fresh[name].obs['pct_mt']).any()
        assert (samples[name].layers['counts'] != before).nnz == 0   # input not modified
        assert 'ambient_rna' not in samples[name].uns['sctidy']
        assert list(obj.obs_names) == list(samples[name].obs_names)


def test_fixed_contamination_mapping_raw_objects_and_single_sample(runs):
    root, _ = runs
    samples = _samples(root)
    raw = st.load_samples({'S2': root / 'S2' / 'raw'}, platform='10x_chromium', min_cells=0,
                          min_features=0, add_qc_metrics=False)['S2']
    out = st.remove_ambient_rna(samples, {'S1': root / 'S1' / 'raw', 'S2': raw},
                                contamination={'S1': 0.05, 'S2': 0.15})
    assert {k: v.uns['sctidy']['ambient_rna']['rho'] for k, v in out.items()} == {'S1': 0.05, 'S2': 0.15}
    assert all(not v.uns['sctidy']['ambient_rna']['estimated'] for v in out.values())
    one = st.remove_ambient_rna(samples['S1'], root / 'S1' / 'raw', contamination=0.1)
    assert type(one) is sctidy_object and one.uns['sctidy']['ambient_rna']['rho'] == 0.1
    np.testing.assert_allclose(one.uns['sctidy']['ambient_rna']['removed_fraction'], 0.1, atol=2e-3)


def test_cluster_column_is_used_instead_of_quick_clustering(runs):
    root, _ = runs
    samples = _samples(root)
    obj = samples['S1'].copy()
    obj.obs['cell_type'] = [f't{i // PER_TYPE}' for i in range(obj.n_obs)]
    out = st.remove_ambient_rna(obj, root / 'S1' / 'raw', cluster_column='cell_type')
    record = out.uns['sctidy']['ambient_rna']
    assert record['clusters'] == 'cell_type' and record['n_clusters'] == N_TYPES
    assert 'cluster_resolution' not in record and abs(record['rho'] - 0.05) < 0.04


def test_second_call_and_bad_inputs_raise(runs, corrected):
    root, _ = runs
    _, out = corrected
    template = str(root / '{sample}' / 'raw')
    with pytest.raises(ValueError, match='overwrite=True'):
        st.remove_ambient_rna(out, template, contamination=0.1)
    samples = _samples(root)
    with pytest.raises(KeyError, match='S2'):
        st.remove_ambient_rna(samples, template, contamination={'S1': 0.1})
    with pytest.raises(ValueError, match='0 <= rho < 1'):
        st.remove_ambient_rna(samples, template, contamination=1.0)
    with pytest.raises(ValueError, match="'{sample}'"):
        st.remove_ambient_rna(samples, root / 'S1' / 'raw', contamination=0.1)
    with pytest.raises(KeyError, match='raw has no entry'):
        st.remove_ambient_rna(samples, {'S1': root / 'S1' / 'raw'}, contamination=0.1)
    with pytest.raises(FileNotFoundError):
        st.remove_ambient_rna(samples, str(root / '{sample}' / 'missing'), contamination=0.1)
    with pytest.raises(ValueError, match='fingerprint|absent'):       # S2 cells against S1 raw
        st.remove_ambient_rna({'S1': samples['S2']}, {'S1': root / 'S1' / 'raw'}, contamination=0.1)
    with pytest.raises(ValueError, match='estimate_arguments cannot set'):
        st.remove_ambient_rna(samples, template, estimate_arguments={'cluster_column': 'x'})
    with pytest.raises(TypeError):
        st.remove_ambient_rna(samples, template, round_to_int=1)
    from sctidy.io.object_io import create_sc_object
    bare = create_sc_object(samples['S1'].layers['counts'], obs_ids=samples['S1'].obs_names,
                               feature_ids=samples['S1'].var_names)
    with pytest.raises(FileNotFoundError):                             # 'auto' is just a path
        st.remove_ambient_rna(bare, 'auto', contamination=0.1)


def test_raw_h5_path_pairs_like_the_directory(runs, tmp_path):
    import h5py
    root, _ = runs
    a = st.load_samples({'S1': root / 'S1' / 'raw'}, platform='10x_chromium', matrix='raw',
                        add_qc_metrics=False, return_type='anndata')['S1']
    m = sparse.csc_matrix(a.layers['counts'].T)
    h5 = tmp_path / 'raw_feature_bc_matrix.h5'
    with h5py.File(h5, 'w') as handle:
        g = handle.create_group('matrix')
        for name, value in (('data', m.data), ('indices', m.indices), ('indptr', m.indptr), ('shape', m.shape)):
            g.create_dataset(name, data=value)
        g.create_dataset('barcodes', data=np.asarray(a.obs_names, dtype='S'))
        f = g.create_group('features')
        f.create_dataset('id', data=np.asarray(a.var['gene_ids'], dtype='S'))
        f.create_dataset('name', data=np.asarray(a.var_names, dtype='S'))
        f.create_dataset('feature_type', data=np.asarray(['Gene Expression'] * a.n_vars, dtype='S'))
    cells = _samples(root)['S1']
    by_h5 = st.remove_ambient_rna(cells, h5, contamination=0.1)
    by_dir = st.remove_ambient_rna(cells, root / 'S1' / 'raw', contamination=0.1)
    assert (by_h5.layers['counts'] != by_dir.layers['counts']).nnz == 0


def test_unavailable_estimate_raises_with_hint(runs):
    root, _ = runs
    samples = _samples(root)
    with pytest.raises(ValueError, match=r"automatic contamination estimate unavailable.*contamination="):
        st.remove_ambient_rna(samples.pick_sub_dict('S1'), str(root / '{sample}' / 'raw'),
                              estimate_arguments={'tfidf_min': 50.0})


def test_decontx_rejects_cells_absent_from_the_raw_droplets(runs):
    # Mismatched barcodes would otherwise put the cells themselves into the background.
    root, _ = runs
    adata = _samples(root)['S1'].adata.copy()
    adata.obs['cell_type'] = [f't{i // PER_TYPE}' for i in range(adata.n_obs)]
    adata.obs_names = ['S1_' + b for b in adata.obs_names]
    with pytest.raises(ValueError, match='absent from the raw droplets'):
        st.remove_ambient_rna(adata, root / 'S1' / 'raw', method='decontx', cluster_column='cell_type')


def test_one_raw_entry_must_match_the_sample_id(runs):
    # A one-entry raw mapping names the sample only when obs has no sample_id.
    root, _ = runs
    obj = _samples(root)['S1']
    with pytest.raises(KeyError, match="raw has no entry for sample 'S1'"):
        st.remove_ambient_rna(obj, {'S2': root / 'S2' / 'raw'}, contamination=0.1)
