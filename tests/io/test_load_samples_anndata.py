"""load_samples on one AnnData / .h5ad holding several samples (processed public data).

The key check: the same 10x data read from per-sample folders and from one combined AnnData
(Ensembl var_names, symbol column, two feature types, normalized X, counts in a layer) give
identical objects.
"""
import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from sctidy.io.object_io import load_samples


def _write_10x(directory, counts, features, barcodes):
    directory.mkdir(parents=True)
    with gzip.open(directory / 'matrix.mtx.gz', 'wb') as handle:
        io.mmwrite(handle, sparse.coo_matrix(counts), field='integer')
    with gzip.open(directory / 'features.tsv.gz', 'wb') as handle:
        handle.write(features.to_csv(sep='\t', header=False, index=False).encode())
    with gzip.open(directory / 'barcodes.tsv.gz', 'wb') as handle:
        handle.write(('\n'.join(barcodes) + '\n').encode())


def _features():
    symbols = ['MT-CO1', 'GENE_A', 'NA', 'DUP', 'DUP', 'RPL3', 'HBB'] + [f'G{i}' for i in range(33)]
    ids = [f'ENSG{i:011d}' for i in range(len(symbols))]
    types = ['Gene Expression'] * (len(symbols) - 2) + ['Antibody Capture'] * 2
    return pd.DataFrame({'id': ids, 'symbol': symbols, 'type': types})


def _counts(seed, n_cells):
    rng = np.random.default_rng(seed)
    x = rng.poisson(0.6, size=(40, n_cells)).astype(np.int64)    # genes x cells
    x[:, :3] = 0                                                  # three empty cells
    return x


@pytest.fixture
def pair(tmp_path):
    features = _features()
    samples = {}
    for name, seed in (('S1', 1), ('S2', 2)):
        counts = _counts(seed, 30)
        barcodes = [f'{name}_AAAC{i:04d}-1' for i in range(counts.shape[1])]
        _write_10x(tmp_path / name, counts, features, barcodes)
        samples[name] = (counts, barcodes)
    combined = sparse.csr_matrix(np.vstack([samples[s][0].T for s in ('S1', 'S2')]))
    obs = pd.DataFrame({'sample': np.repeat(['S1', 'S2'], 30),
                        'donor': np.repeat(['D1', 'D1'], 30),
                        'author_label': 'x'},
                       index=samples['S1'][1] + samples['S2'][1])
    var = pd.DataFrame({'gene_symbols': features['symbol'].replace('NA', np.nan).to_numpy(),
                        'feature_types': features['type'].to_numpy()},
                       index=features['id'].to_numpy())
    normalized = combined.astype(float).multiply(1 / np.maximum(combined.sum(axis=1), 1)).tocsr()
    normalized.data = np.log1p(normalized.data * 1e4)
    a = ad.AnnData(normalized, obs=obs, var=var)
    a.layers['counts'] = combined
    return tmp_path, a


def _kw():
    return dict(platform='10x_chromium', species='human', min_cells=1, min_features=2)


def test_same_objects_as_folders(pair, capsys):
    root, a = pair
    folders = load_samples({'S1': root / 'S1', 'S2': root / 'S2'}, **_kw())
    combined = load_samples(a, **_kw())
    assert 'samples : obs[\'sample\'] (auto; nested in donor)' in capsys.readouterr().out
    assert list(combined) == ['S1', 'S2']
    for s in ('S1', 'S2'):
        f, c = folders[s].adata, combined[s].adata
        assert list(c.obs_names) == list(f.obs_names)
        assert list(c.var_names) == list(f.var_names)
        assert list(c.var['gene_ids']) == list(f.var['gene_ids'])
        assert (c.X != f.X).nnz == 0 and (c.layers['counts'] != f.layers['counts']).nnz == 0
        for column in ('sample_id', 'nCount_RNA', 'nFeature_RNA', 'pct_mt', 'pct_hb', 'pct_rb'):
            np.testing.assert_array_equal(c.obs[column].to_numpy(), f.obs[column].to_numpy())
        assert c.obs['author_label'].eq('x').all()
        record = c.uns['sctidy']['import']
        assert record['platform'] == '10x_chromium' and record['split_by'] == 'sample'
        assert record['counts_source'] == 'layer:counts'
        assert f.uns['sctidy']['import']['platform'] == '10x_chromium'
    assert 'GENE-A' in combined['S1'].adata.var_names and 'MT-CO1' in combined['S1'].adata.var_names


def test_h5ad_path_and_raw_counts(pair, tmp_path):
    _, a = pair
    b = ad.AnnData(a.X.copy(), obs=a.obs.copy(), var=a.var.copy())
    b.raw = ad.AnnData(a.layers['counts'].copy(), obs=a.obs.copy(), var=a.var[[]].copy())
    path = tmp_path / 'public.h5ad'
    b.write_h5ad(path)
    out = load_samples(path, **_kw())
    reference = load_samples(a, **_kw())
    assert out['S1'].adata.uns['sctidy']['import']['counts_source'] == 'raw'
    assert list(out['S1'].adata.var_names) == list(reference['S1'].adata.var_names)
    assert (out['S2'].adata.X != reference['S2'].adata.X).nnz == 0


def test_normalized_only_raises(pair):
    _, a = pair
    b = ad.AnnData(a.X.copy(), obs=a.obs.copy(), var=a.var.copy())
    with pytest.raises(ValueError, match='no raw integer counts'):
        load_samples(b, **_kw())


def test_split_detection(pair):
    _, a = pair
    b = a.copy()
    b.obs['batch'] = np.tile(['B1', 'B2'], 30)          # crosses the samples
    with pytest.raises(ValueError, match='do not nest'):
        load_samples(b, **_kw())
    assert list(load_samples(b, split_by='sample', **_kw())) == ['S1', 'S2']
    c = a.copy()
    c.obs = c.obs[['author_label']]
    with pytest.warns(UserWarning, match='one sample'):
        out = load_samples(c, **_kw())
    assert list(out) == ['sample']
    d = a.copy()
    d.obs = d.obs.rename(columns={'sample': 'orig.ident'})   # Seurat name; '.' matches '_'
    assert list(load_samples(d, **_kw())) == ['S1', 'S2']


def test_platform_auto(pair):
    _, a = pair
    with pytest.raises(ValueError, match="obs\\['assay'\\]"):
        load_samples(a, platform='auto', min_cells=1, min_features=2)
    b = a.copy()
    b.obs['assay'] = np.repeat(["10x 3' v3", 'Drop-seq'], 30)
    out = load_samples(b, platform='auto', min_cells=1, min_features=2)
    assert out['S1'].adata.uns['sctidy']['import']['platform'] == '10x_chromium'
    assert out['S2'].adata.uns['sctidy']['import']['platform'] == 'other_single_cell'
    b.obs['assay'] = 'Visium Spatial Gene Expression'
    with pytest.raises(ValueError, match='spatial'):
        load_samples(b, platform='auto', min_cells=1, min_features=2)
    with pytest.raises(ValueError, match='platform must be'):
        load_samples(a, platform='visium')


def test_existing_qc_columns_recomputed_and_symbol_column(pair):
    _, a = pair
    b = a.copy()
    b.obs['nCount_RNA'] = -1.0
    with pytest.warns(UserWarning, match='recomputed'):
        out = load_samples(b, **_kw())
    assert (out['S1'].adata.obs['nCount_RNA'] > 0).all()
    c = a.copy()
    c.var.index = c.var['gene_symbols'].fillna('X').astype(str) + '_' + np.arange(c.n_vars).astype(str)
    c.var['gene_ids'] = a.var_names.to_numpy()
    out = load_samples(c, **_kw())
    assert out['S1'].adata.var_names[0] == 'MT-CO1-0'          # symbols kept as var_names
    assert out['S1'].adata.var['gene_ids'].iloc[0] == 'ENSG00000000000'


def test_gene_biotype_column_is_not_a_feature_type(pair):
    # Regression (2026-12-15, CELLxGENE Cao2020): var['feature_type'] holds gene biotypes; it was
    # read as 10x feature types and raised for lack of 'Gene Expression'.
    _, a = pair
    b = a.copy()
    b.var = b.var.drop(columns='feature_types')
    b.var['feature_type'] = np.where(np.arange(b.n_vars) % 2, 'lncRNA', 'protein_coding')
    out = load_samples(b, **_kw())
    assert out['S1'].adata.n_vars == 40 and 'feature_type' not in out['S1'].adata.var
    assert 'gene biotypes' in out['S1'].adata.uns['sctidy']['import']['gene_names']
    c = a.copy()
    c.var['feature_types'] = c.var['feature_types'].replace('Gene Expression', 'GEX')
    with pytest.raises(ValueError, match='without'):
        load_samples(c, **_kw())


def test_qc_metric_warning_once_with_sample_names(pair):
    # Wang2018 has no MT genes: the add_qc_metrics warning was printed once per library.
    import warnings
    _, a = pair
    b = a[:, a.var['gene_symbols'].fillna('') != 'MT-CO1'].copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        load_samples(b, **_kw())
    mt = [str(w.message) for w in caught if "no feature matches '^MT-'" in str(w.message)]
    assert len(mt) == 1 and mt[0].endswith('[samples: S1, S2]')


def test_anndata_options_rejected_for_folders(pair):
    root, _ = pair
    with pytest.raises(ValueError, match='split_by and gene_symbol_column'):
        load_samples({'S1': root / 'S1'}, split_by='sample', **_kw())


def test_species_recorded_from_argument_or_ensembl_ids(pair):
    from sctidy.workflows.samples_workflow import get_species
    root, a = pair
    kw = {k: v for k, v in _kw().items() if k != 'species'}
    # Ensembl IDs (ENSG) give the species when it is not passed, for folders and AnnData input
    for samples in (load_samples(a, **kw), load_samples({'S1': root / 'S1'}, **kw)):
        assert {get_species(s) for s in samples.values()} == {'human'}
    with pytest.raises(ValueError, match=r"species='mouse', but the Ensembl gene IDs are human"):
        load_samples(a, species='mouse', **kw)
    # no Ensembl IDs and no species: an error naming set_species, not a silent human default
    b = a.copy()
    b.var_names = b.var['gene_symbols'].fillna('NA').astype(str).to_numpy()
    b.var_names_make_unique()
    del b.var['gene_symbols']
    with pytest.raises(ValueError, match=r"load_samples \(sample 'S1'\): the species is unknown"):
        load_samples(b, **kw)
    assert get_species(load_samples(b, species='human', **kw)) == 'human'
