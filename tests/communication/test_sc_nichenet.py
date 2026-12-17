"""NicheNet port: prior store, rds reader, analysis contract and error paths.

Default (non-oracle) path on the bundled synthetic fixture
(tests/fixtures/nichenet, made by make_fixture.py/make_fixture.R; no Zenodo
data). The expected_* tables there are nichenetr 2.2.1.1 / Seurat 6.0.1 /
presto 1.1.0 (R 4.6.2) outputs on the same synthetic inputs, written by
benchmarks/nichenet_frozen/exporter.R (versions.json; regenerated 2026-11-30:
ligand activities byte-identical to the earlier Seurat 6.0.0 tables,
prioritization within 1.5e-14); the live R comparison is
tests/communication/test_sc_nichenet_r_oracle.py (opt-in).
"""
import gzip
import hashlib
import json
import shutil
import struct

from tests import _paths
import numpy as np
import pandas as pd
import pytest

from tests._nichenet_data import FIXTURE, synthetic_expression, synthetic_prior
from sctidy.communication import nichenet_prior as store
from sctidy.communication import nichenet as nn
from sctidy.io._rds_reader import RdsError, read_rds, to_pandas

SYNTHETIC_FILES = {'ligand_target_matrix': 'synthetic_ligand_target_matrix.rds',
                   'lr_network': 'synthetic_lr_network.rds',
                   'weighted_networks': 'synthetic_weighted_networks.rds'}
SOURCE_DIR = _paths.directory('SCTIDY_NICHENET_SOURCE_DIR', 'nichenet_source_dir')
RUN = dict(source='X', groupby='celltype', receiver='Tcell', condition_column='condition',
           condition_oi='stim', condition_reference='ctrl', species='human')


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


@pytest.fixture
def synthetic_sources(monkeypatch):
    """Point the human prior at the synthetic rds files (names and MD5)."""
    files = {role: (name, _md5(FIXTURE / name)) for role, name in SYNTHETIC_FILES.items()}
    monkeypatch.setitem(store.SOURCE_FILES, 'human', files)
    return files


@pytest.fixture(scope='module')
def data():
    return synthetic_expression()


@pytest.fixture(scope='module')
def prior():
    return synthetic_prior()


@pytest.fixture(scope='module')
def result(data, prior):
    return nn.run_nichenet(data, prior=prior, **RUN)


# ---------------------------------------------------------------- rds reader
def test_rds_reader_reads_synthetic_prior(prior):
    matrix = to_pandas(read_rds(FIXTURE / SYNTHETIC_FILES['ligand_target_matrix']))
    pd.testing.assert_frame_equal(matrix, prior['ligand_target_matrix'], check_exact=True,
                                  check_index_type=False, check_column_type=False)
    lr = to_pandas(read_rds(FIXTURE / SYNTHETIC_FILES['lr_network']))
    pd.testing.assert_frame_equal(lr, prior['lr_network'], check_dtype=False)
    weighted = read_rds(FIXTURE / SYNTHETIC_FILES['weighted_networks'])
    assert list(weighted.attr('names').value) == ['lr_sig', 'gr']
    lr_sig = to_pandas(weighted.value[0])
    pd.testing.assert_frame_equal(lr_sig, prior['weighted_networks']['lr_sig'], check_dtype=False)


def _rds_bytes(sexp_flags):
    header = b'X\n' + struct.pack('>iii', 3, 0x040500, 0x030500) + struct.pack('>i', 5) + b'UTF-8'
    return gzip.compress(header + struct.pack('>i', sexp_flags))


@pytest.mark.parametrize('flags, name', [(3, 'CLOSXP'), (4, 'ENVSXP'), (25, 'S4SXP')])
def test_rds_reader_rejects_unsupported_types(tmp_path, flags, name):
    path = tmp_path / 'object.rds'
    path.write_bytes(_rds_bytes(flags))
    with pytest.raises(RdsError, match=f'unsupported R SEXP type {flags} \\({name}\\)'):
        read_rds(path)


def test_rds_reader_rejects_other_formats(tmp_path):
    path = tmp_path / 'ascii.rds'
    path.write_bytes(b'A\n3\n')
    with pytest.raises(RdsError, match='neither gzip'):
        read_rds(path)
    path.write_bytes(gzip.compress(b'A\n3\n'))
    with pytest.raises(RdsError, match='only XDR'):
        read_rds(path)


# ---------------------------------------------------------------- prior store
def test_md5_constants_match_published_md5sums():
    md5sums = SOURCE_DIR / 'MD5SUMS'
    if not md5sums.is_file():
        pytest.skip('NicheNet source directory (SCTIDY_NICHENET_SOURCE_DIR) not available')
    published = dict(line.split()[::-1] for line in md5sums.read_text().splitlines() if line.strip())
    constants = {name: md5 for files in store.SOURCE_FILES.values() for name, md5 in files.values()}
    assert constants == published


def test_convert_from_source_dir_and_load(tmp_path, synthetic_sources, prior):
    manifest = store.download_nichenet_prior(species='human', cache_dir=tmp_path, source_dir=FIXTURE)
    assert manifest['source'] == 'local source_dir' and manifest['doi'] == store.ZENODO_DOI
    assert [x['md5'] for x in manifest['source_files']] == [m for _, m in synthetic_sources.values()]
    loaded = store.load_nichenet_prior(species='human', cache_dir=tmp_path)
    pd.testing.assert_frame_equal(loaded['ligand_target_matrix'], prior['ligand_target_matrix'],
                                  check_exact=True)
    pd.testing.assert_frame_equal(loaded['lr_network'], prior['lr_network'])
    for key in ('lr_sig', 'gr'):
        pd.testing.assert_frame_equal(loaded['weighted_networks'][key],
                                      prior['weighted_networks'][key], check_exact=True)
    assert loaded['manifest'] == manifest
    assert sorted(p.name for p in tmp_path.iterdir()) == ['nichenet_v2_human.h5',
                                                          'nichenet_v2_human.json']
    # existing conversion is reused unless overwrite=True
    again = store.download_nichenet_prior(species='human', cache_dir=tmp_path, source_dir=FIXTURE)
    assert again['converted_at'] == manifest['converted_at']


def test_mocked_download(tmp_path, monkeypatch, synthetic_sources, prior):
    calls = []

    def fake_download(url, destination):
        calls.append(url)
        name = url.split('/files/')[1].split('?')[0]
        shutil.copy(FIXTURE / name, destination)

    monkeypatch.setattr(store, '_download', fake_download)
    monkeypatch.setenv(store.CACHE_ENV, str(tmp_path / 'env-cache'))
    manifest = store.download_nichenet_prior(species='human')
    assert calls == [f'https://zenodo.org/records/7074291/files/{name}?download=1'
                     for name in SYNTHETIC_FILES.values()]
    cache = tmp_path / 'env-cache'
    assert manifest['source'] == 'zenodo download' and manifest['zenodo_record'] == '7074291'
    assert manifest['license'] == 'CC-BY-4.0'
    assert manifest['converted_sha256'] == hashlib.sha256(
        (cache / 'nichenet_v2_human.h5').read_bytes()).hexdigest()
    assert json.loads((cache / 'nichenet_v2_human.json').read_text()) == manifest
    assert {'converted_at', 'sctidy_version', 'shapes', 'citation'} <= set(manifest)
    assert sorted(p.name for p in cache.iterdir()) == ['nichenet_v2_human.h5',
                                                       'nichenet_v2_human.json']
    loaded = store.load_nichenet_prior(species='human')          # env-var cache
    pd.testing.assert_frame_equal(loaded['ligand_target_matrix'], prior['ligand_target_matrix'])


def test_md5_mismatch_refuses_conversion(tmp_path, monkeypatch, synthetic_sources):
    files = dict(synthetic_sources)
    files['lr_network'] = (files['lr_network'][0], '0' * 32)
    monkeypatch.setitem(store.SOURCE_FILES, 'human', files)
    with pytest.raises(ValueError, match='MD5 mismatch for synthetic_lr_network.rds'):
        store.download_nichenet_prior(species='human', cache_dir=tmp_path, source_dir=FIXTURE)
    assert list(tmp_path.iterdir()) == []


def test_missing_cache_explains_download(tmp_path):
    with pytest.raises(FileNotFoundError, match='download_nichenet_prior\\(species=\'mouse\'\\)'):
        store.load_nichenet_prior(species='mouse', cache_dir=tmp_path)


def test_tampered_cache_is_rejected(tmp_path, synthetic_sources):
    store.download_nichenet_prior(species='human', cache_dir=tmp_path, source_dir=FIXTURE)
    with open(tmp_path / 'nichenet_v2_human.h5', 'ab') as handle:
        handle.write(b'\0')
    with pytest.raises(ValueError, match='SHA-256'):
        store.load_nichenet_prior(species='human', cache_dir=tmp_path)


def test_wrong_species_and_arguments(tmp_path, data, prior):
    with pytest.raises(ValueError, match="species must be 'human' or 'mouse'.*use species='mouse'"):
        store.load_nichenet_prior(species='mm10', cache_dir=tmp_path)
    with pytest.raises(ValueError, match="species must be 'human' or 'mouse'"):
        store.download_nichenet_prior(species='rat', cache_dir=tmp_path)
    with pytest.raises(TypeError, match='overwrite'):
        store.download_nichenet_prior(species='human', cache_dir=tmp_path, overwrite=1)
    with pytest.raises(FileNotFoundError, match='source_dir'):
        store.download_nichenet_prior(species='human', cache_dir=tmp_path, source_dir=tmp_path / 'absent')
    mouse_prior = dict(prior, manifest={'species': 'mouse'})
    with pytest.raises(ValueError, match="prior is for species='mouse'"):
        nn.run_nichenet(data, prior=mouse_prior, **RUN)


# ---------------------------------------------------------------- analysis
def test_run_nichenet_matches_pinned_nichenetr_output(data, result):
    expected = pd.read_csv(FIXTURE / 'expected_default_ligand_activities.csv',
                           float_precision='round_trip')
    got = result['ligand_activities']
    assert got['test_ligand'].tolist() == expected['test_ligand'].tolist()
    np.testing.assert_allclose(got[expected.columns[1:]].to_numpy(),
                               expected[expected.columns[1:]].to_numpy(), rtol=0, atol=1e-12)


def test_run_nichenet_contract(data, prior, result):
    before = data.copy()
    again = nn.run_nichenet(data, prior=prior, **RUN)
    assert data.obs.equals(before.obs) and (data.X != before.X).nnz == 0
    assert data.uns.keys() == before.uns.keys()
    assert set(again) == set(result)
    pd.testing.assert_frame_equal(again['ligand_activities'], result['ligand_activities'])
    activities = result['ligand_activities']
    assert list(activities.columns) == ['test_ligand', 'auroc', 'aupr', 'aupr_corrected',
                                        'pearson', 'rank']
    assert activities['aupr_corrected'].is_monotonic_decreasing
    assert result['top_ligands'] == activities['test_ligand'].tolist()      # 9 ligands <= 30
    assert set(result['geneset_oi']) <= set(result['background_expressed_genes'])
    assert 'L07' not in result['potential_ligands']           # not expressed by any sender
    assert 'L08' not in result['potential_ligands']           # its receptor R07 is not expressed
    assert 'L99' not in result['expressed_ligands']           # ligand absent from the data
    matrix = result['ligand_target_matrix']
    assert list(matrix.index) == result['top_ligands'][::-1][:len(matrix)]
    assert result['ligand_receptor_df'].columns.tolist() == ['ligand', 'receptor', 'weight']
    assert result['provenance']['port_of'].startswith('nichenetr 2.2.1.1')
    assert result['parameters']['top_n_targets'] == 200


def test_scTidy_object_facade(data, prior, result):
    from sctidy.core.tidy_object import sctidy_object
    out = sctidy_object(data.copy()).run_nichenet(prior=prior, **RUN)
    pd.testing.assert_frame_equal(out['ligand_activities'], result['ligand_activities'])


def test_geneset_up_down(data, prior):
    up = nn.run_nichenet(data, prior=prior, regulation='up', **RUN)
    down = nn.run_nichenet(data, prior=prior, regulation='down', **RUN)
    de = up['receiver_de'].set_index('gene_id')
    assert (de.loc[up['geneset_oi'], 'avg_log2_fc'] >= 0.25).all()
    # deviation from nichenetr (which uses avg_log2FC <= +lfc_cutoff): down means <= -lfc_cutoff
    assert (de.loc[down['geneset_oi'], 'avg_log2_fc'] <= -0.25).all()
    assert not set(up['geneset_oi']) & set(down['geneset_oi'])


def test_predict_ligand_activities_ties_and_errors(prior):
    ltm = prior['ligand_target_matrix'].copy()
    ltm['L07'] = 0.002                                        # constant prediction
    geneset = [f'G{i:03d}' for i in range(1, 11)]
    background = [f'G{i:03d}' for i in range(1, 81)]
    out = nn.predict_ligand_activities(geneset, background_expressed_genes=background,
                                       ligand_target_matrix=ltm, potential_ligands=['L07', 'L01'])
    row = out.set_index('test_ligand').loc['L07']
    # one tied cutoff: AUROC 0.5, precision of the single point = prevalence, Pearson NA
    assert row['auroc'] == 0.5 and np.isnan(row['pearson'])
    assert row['aupr'] == pytest.approx((1 + 10 / 80) / 2) and row['aupr_corrected'] > 0
    ltm.loc['G050', 'L01'] = np.inf
    with pytest.raises(ValueError, match='infinite'):
        nn.predict_ligand_activities(geneset, background_expressed_genes=background,
                                     ligand_target_matrix=ltm, potential_ligands=['L01'])
    with pytest.raises(ValueError, match='not in ligand_target_matrix'):
        nn.predict_ligand_activities(geneset, background_expressed_genes=background,
                                     ligand_target_matrix=ltm, potential_ligands=['NOPE'])
    with pytest.raises(ValueError, match='same response'):
        nn.predict_ligand_activities(geneset, background_expressed_genes=geneset,
                                     ligand_target_matrix=ltm, potential_ligands=['L01'])


def test_ligand_target_links_and_visualization(prior):
    ltm = prior['ligand_target_matrix']
    geneset = ['G030', 'G001', 'G002', 'X001', 'G100']
    links = nn.get_weighted_ligand_target_links('L01', gene_set=geneset, ligand_target_matrix=ltm,
                                                n=30)
    threshold = ltm['L01'].nlargest(30).min()
    expected = [g for g in ltm.index if g in set(geneset) and ltm.loc[g, 'L01'] >= threshold]
    assert len(expected) >= 2 and links['target'].tolist() == expected     # matrix row order
    assert links['weight'].tolist() == ltm.loc[expected, 'L01'].tolist()
    empty = nn.get_weighted_ligand_target_links('L06', gene_set=['G150'], ligand_target_matrix=ltm, n=1)
    assert empty['ligand'].tolist() == ['L06'] and empty[['target', 'weight']].isna().all(axis=None)
    with pytest.raises(ValueError, match='drop them first'):
        nn.prepare_ligand_target_visualization(empty, ligand_target_matrix=ltm)


def test_prioritization_matches_pinned_nichenetr_output(data, prior, result):
    lr = prior['lr_network']
    lr_f = lr[lr['from'].isin(result['ligand_activities']['test_ligand'])
              & lr['to'].isin(result['expressed_receptors'])][['from', 'to']]
    info = nn.generate_info_tables(data, source='X', groupby='celltype', senders_oi=['Bcell', 'Mono'],
                                   receivers_oi='Tcell', lr_network_filtered=lr_f,
                                   condition_column='condition', condition_oi='stim',
                                   condition_reference='ctrl')
    table = nn.generate_prioritization_tables(
        info['sender_receiver_info'], sender_receiver_de=info['sender_receiver_de'],
        ligand_activities=result['ligand_activities'], lr_condition_de=info['lr_condition_de'])
    # Pinned nichenetr output keeps the R column names; compare in nichenetr names.
    table = table.rename(columns=nn._NICHENETR_COLUMNS)
    expected = pd.read_csv(FIXTURE / 'expected_prioritization_default.csv',
                           float_precision='round_trip')
    assert list(table.columns) == list(expected.columns)
    for column in expected.columns:
        if expected[column].dtype.kind == 'f':
            np.testing.assert_allclose(table[column].to_numpy(float), expected[column].to_numpy(),
                                       rtol=1e-13, atol=1e-12, err_msg=column)
        else:
            assert table[column].tolist() == expected[column].tolist(), column
    with pytest.raises(ValueError, match='lr_condition_de is None'):
        nn.generate_prioritization_tables(info['sender_receiver_info'],
                                          sender_receiver_de=info['sender_receiver_de'],
                                          ligand_activities=result['ligand_activities'])
    with pytest.raises(ValueError, match='missing'):
        nn.generate_prioritization_tables(info['sender_receiver_info'],
                                          sender_receiver_de=info['sender_receiver_de'],
                                          ligand_activities=result['ligand_activities'],
                                          prioritizing_weights={'de_ligand': 1})
    with pytest.raises(ValueError, match='lr_condition_de'):
        nn.generate_prioritization_tables(
            info['sender_receiver_info'], sender_receiver_de=info['sender_receiver_de'],
            ligand_activities=result['ligand_activities'],
            prioritizing_weights=dict.fromkeys(nn.WEIGHT_NAMES, 1))
    with pytest.raises(ValueError, match='absent from the source'):
        nn.generate_info_tables(data, source='X', groupby='celltype', senders_oi='Bcell',
                                receivers_oi='Tcell', scenario='one_condition',
                                lr_network_filtered=pd.DataFrame({'from': ['L99'], 'to': ['R01']}))


def test_input_errors(data, prior, tmp_path):
    bulk = data.copy()
    bulk.uns['sctidy']['data_type'] = 'bulk'
    with pytest.raises(ValueError, match='single-cell method and received a bulk object'):
        nn.run_nichenet(bulk, prior=prior, **RUN)
    with pytest.raises(ValueError, match='single-cell method'):
        nn.get_expressed_genes(bulk, source='X', groupby='celltype', cell_type='Tcell')
    unregistered = data.copy()
    unregistered.uns['sctidy'] = {}
    with pytest.raises(ValueError, match='log1p_normalized'):
        nn.run_nichenet(unregistered, prior=prior, **RUN)
    with pytest.raises(ValueError, match='receiver'):
        nn.run_nichenet(data, prior=prior, **dict(RUN, receiver='NK'))
    with pytest.raises(ValueError, match='condition_oi'):
        nn.run_nichenet(data, prior=prior, **dict(RUN, condition_oi='other'))
    with pytest.raises(ValueError, match="regulation should be 'DE', 'up' or 'down'"):
        nn.run_nichenet(data, prior=prior, regulation='all', **RUN)
    with pytest.raises(ValueError, match='load_nichenet_prior'):
        nn.run_nichenet(data, prior={'ligand_target_matrix': prior['ligand_target_matrix']}, **RUN)
    with pytest.raises(ValueError, match='No genes were differentially expressed'):
        nn.run_nichenet(data, prior=prior, log2_fc_cutoff=50, **RUN)
    with pytest.raises(FileNotFoundError, match='download_nichenet_prior'):
        nn.run_nichenet(data, cache_dir=tmp_path, **RUN)


def test_get_expressed_genes(data):
    genes = nn.get_expressed_genes(data, source='X', groupby='celltype', cell_type='Tcell', pct=0.1)
    assert 'R01' in genes and 'R07' not in genes and 'L01' not in genes
    assert genes == [g for g in data.var_names if g in set(genes)]
    pooled = nn.get_expressed_genes(data, source='X', groupby='celltype',
                                    cell_type=['Bcell', 'Mono'], pct=0.1)
    assert 'L01' in pooled
    with pytest.raises(ValueError, match='cell types not in'):
        nn.get_expressed_genes(data, source='X', groupby='celltype', cell_type='NK')


def test_plot_ligand_target_heatmap(result):
    import matplotlib.pyplot as plt
    plot = nn.plot_nichenet_ligand_target_heatmap(result)
    figure = plot.draw()
    assert plot.data['score'].sum() == pytest.approx(result['ligand_target_matrix'].to_numpy().sum())
    assert list(plot.data['y'].cat.categories) == list(result['ligand_target_matrix'].index)
    plt.close(figure)
    with pytest.raises(ValueError, match='no prepared ligand-target matrix'):
        nn.plot_nichenet_ligand_target_heatmap({'ligand_target_matrix': None})


def test_process_table_to_ic_rejects_retired_seurat_columns():
    # R/Seurat exports keep p_val/p_val_adj; they are not aliases of the scTidy names.
    lr = pd.DataFrame({'from': ['L'], 'to': ['R']})
    table = pd.DataFrame({'gene_id': ['L', 'R'], 'avg_log2_fc': [1.0, 2.0],
                          'p_val': [0.1, 0.1], 'p_val_adj': [0.2, 0.2]})
    with pytest.raises(ValueError, match="'p_val' was renamed to 'p_value'"):
        nn.process_table_to_ic(table, table_type='group_DE', lr_network=lr)
    ok = table.rename(columns={'p_val': 'p_value', 'p_val_adj': 'adjusted_p_value'})
    out = nn.process_table_to_ic(ok, table_type='group_DE', lr_network=lr)
    assert list(out.columns) == ['ligand', 'receptor', 'lfc_ligand', 'lfc_receptor',
                                 'ligand_receptor_avg_log2_fc', 'ligand_p_value',
                                 'ligand_adjusted_p_value', 'receptor_p_value',
                                 'receptor_adjusted_p_value']
