"""Synthetic spatial platform contract and downstream integration tests."""
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse
from sctidy.io.object_io import load_samples
from sctidy.io.spatial_io import read_visium, read_visium_hd, read_stereoseq
from sctidy.core.tidy_object import sctidy_object


def fixture_10x(root, h5=False, old=False):
    root.mkdir(parents=True, exist_ok=True)
    matrix = sparse.csc_matrix([[1, 0, 3], [0, 2, 0]])
    if h5:
        with h5py.File(root / 'filtered_feature_bc_matrix.h5', 'w') as f:
            m = f.create_group('matrix')
            for name, value in [('data', matrix.data), ('indices', matrix.indices),
                                ('indptr', matrix.indptr), ('shape', matrix.shape)]:
                m[name] = value
            m['barcodes'] = np.array(['AA', 'BB', 'NA'], dtype='S')
            g = m.create_group('features')
            for name, value in [('id', ['g1', 'g2']), ('name', ['NA', 'shared']),
                                ('feature_type', ['Gene Expression'] * 2), ('genome', ['test'] * 2)]:
                g[name] = np.array(value, dtype='S')
    else:
        folder = root / 'filtered_feature_bc_matrix'
        folder.mkdir()
        io.mmwrite(folder / 'matrix.mtx', matrix)
        (folder / 'features.tsv').write_text('g1\tNA\tGene Expression\ng2\tshared\tGene Expression\n')
        (folder / 'barcodes.tsv').write_text('AA\nBB\nNA\n')
    spatial = root / 'spatial'
    spatial.mkdir(exist_ok=True)
    columns = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres']
    positions = pd.DataFrame([['NA', 1, 2, 4, 30, 300], ['AA', 1, 0, 0, 0, 0],
                              ['EXTRA', 0, 3, 3, 99, 99], ['BB', 0, 1, 2, 20, 200]], columns=columns)
    positions.to_csv(spatial / ('tissue_positions_list.csv' if old else 'tissue_positions.csv'), index=False, header=not old)
    return root


def gem(path, count='MIDCount'):
    text = f'#FileFormat=GEMv0.2\ngeneID\tgeneName\tx\ty\t{count}\ng1\tshared\t0\t0\t1\ng1\tshared\t1\t1\t2\ng2\tshared\t2\t0\t3\nNA\t\t-1\t0\t0\n'
    if str(path).endswith('.gz'):
        with gzip.open(path, 'wt') as f:
            f.write(text)
    else:
        path.write_text(text)
    return path


def snapshot(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('h5,old', [(False, False), (False, True), (True, False)])
def test_visium_alignment_roundtrip(tmp_path, h5, old):
    root = fixture_10x(tmp_path / 'outs', h5=h5, old=old)
    before = snapshot(root)
    a = read_visium(root, sample_id='s')
    assert isinstance(a, sctidy_object) and isinstance(a.adata, ad.AnnData)
    assert list(a.obs_names) == ['s:AA', 's:BB', 's:NA']
    np.testing.assert_array_equal(a.obsm['spatial'], [[0, 0], [200, 20], [300, 30]])
    np.testing.assert_array_equal(a.X.toarray(), [[1, 0], [0, 2], [3, 0]])
    assert a.X.sum() == 6 and a.obs['in_tissue'].tolist() == [1, 0, 1]
    assert a.uns['sctidy']['defaults']['source'] == 'layer:counts'
    a.X.data[0] = 100
    assert a.layers['counts'][0, 0] == 1
    b = read_visium(root, sample_id='s')
    a.uns['spatial']['s']['metadata']['origin'] = 'changed'
    assert b.uns['spatial']['s']['metadata']['origin'] != 'changed'
    b.write_h5ad(tmp_path / 'test.h5ad')
    c = ad.read_h5ad(tmp_path / 'test.h5ad')
    pd.testing.assert_frame_equal(c.obs, b.obs, check_categorical=False)
    # Seurat feature names: symbol NA -> ID; IDs in var['gene_ids']
    assert list(c.var_names) == ['g1', 'shared'] and list(c.var['gene_ids']) == ['g1', 'g2']
    np.testing.assert_array_equal(c.layers['counts'].toarray(), b.layers['counts'].toarray())
    assert snapshot(root) == before
    tissue = read_visium(root, sample_id='s', tissue_only=True)
    assert tissue.obs['original_barcode'].tolist() == ['AA', 'NA']



def test_load_samples_visium_names_columns_qc_and_no_concatenation(tmp_path):
    a, b = fixture_10x(tmp_path / 'A' / 'outs'), fixture_10x(tmp_path / 'B' / 'outs')
    before = (snapshot(a), snapshot(b))
    samples = load_samples({'second': b, 'first': a}, platform='visium', sample_column='sample', species='human')
    assert list(samples) == ['second', 'first']
    first = samples['first']
    assert list(first.obs_names) == ['first:AA', 'first:NA']           # tissue_only=True default
    assert first.obs['sample'].tolist() == ['first', 'first']
    assert first.obs['sample_id'].tolist() == ['first', 'first']
    assert {'pct_mt', 'pct_hb', 'pct_rb'} <= set(first.obs.columns)
    assert (first.obs[['pct_mt', 'pct_hb', 'pct_rb']] == 0).all().all()
    assert list(first.uns['spatial']) == ['first']
    assert list(samples['second'].uns['spatial']) == ['second']
    assert (snapshot(a), snapshot(b)) == before


def test_load_samples_visium_sequence_options_and_errors(tmp_path):
    first, second = tmp_path / 'S1', tmp_path / 'S2'
    fixture_10x(first)
    fixture_10x(second)
    samples = load_samples([first, second], platform='visium', sample_column='batch',
                           add_qc_metrics=False, reader_options={'tissue_only': False}, species='human')
    assert list(samples) == ['S1', 'S2']
    assert samples['S1'].obs['batch'].tolist() == ['S1'] * 3
    assert 'pct_mt' not in samples['S1'].obs
    assert len(load_samples({'S1': first}, platform='visium', species='human')['S1'].obs) == 2
    assert type(load_samples({'S1': first}, platform='visium', return_type='anndata', species='human')['S1']) is ad.AnnData
    for paths, error in [({}, 'not be empty'),
                         (pd.Series([first, second], index=['S1', 'S1']), 'unique'),
                         ({'': first}, 'unique and nonblank'),
                         ({'S1': tmp_path / 'absent'}, 'not found')]:
        with pytest.raises((ValueError, FileNotFoundError), match=error):
            load_samples(paths, platform='visium', species='human')
    with pytest.raises(TypeError, match='mapping'):
        load_samples(str(first), platform='visium', species='human')
    with pytest.raises(TypeError, match='bool'):
        load_samples({'S1': first}, platform='visium', add_qc_metrics=1, species='human')
    with pytest.raises(ValueError, match='already holds other values'):
        load_samples({'S1': first}, platform='visium', sample_column='in_tissue', species='human')
    with pytest.raises(ValueError, match='sample_column'):
        load_samples({'S1': first}, platform='visium', sample_column=' ', species='human')


def test_find_sample_paths_visium(tmp_path):
    from sctidy.io.object_io import find_sample_paths
    fixture_10x(tmp_path / 'runs' / 'B' / 'outs')
    fixture_10x(tmp_path / 'runs' / 'A')
    (tmp_path / 'runs' / 'notes').mkdir()
    paths = find_sample_paths(tmp_path / 'runs', platform='visium')
    assert paths == {'A': str((tmp_path / 'runs' / 'A').resolve()),
                     'B': str((tmp_path / 'runs' / 'B' / 'outs').resolve())}
    assert list(load_samples(paths, platform='visium', species='human')) == ['A', 'B']
    with pytest.raises(ValueError, match="apply only to platform='10x_chromium'"):
        find_sample_paths(tmp_path / 'runs', platform='visium', matrix='raw')
    with pytest.raises(ValueError, match='one GEF/GEM file per sample'):
        find_sample_paths(tmp_path / 'runs', platform='stereoseq')


def test_hd_resolution_and_csv(tmp_path):
    root = fixture_10x(tmp_path / 'outs' / 'binned_outputs' / 'square_008um')
    with pytest.raises(ValueError, match='explicit'):
        read_visium_hd(tmp_path / 'outs', sample_id='hd')
    with pytest.raises(ValueError, match='CSV'):
        read_visium_hd(root, sample_id='hd')
    a = read_visium_hd(tmp_path / 'outs', bin_size=8, sample_id='hd', positions_file='spatial/tissue_positions.csv')
    assert set(a.obs['observation_unit']) == {'square_bin'}
    assert a.uns['spatial']['hd']['metadata']['bin_size'] == 8
    a.write_h5ad(tmp_path / 'hd.h5ad')
    restored = ad.read_h5ad(tmp_path / 'hd.h5ad')
    assert restored.uns['spatial']['hd']['metadata']['bin_size'] == 8
    np.testing.assert_array_equal(restored.obsm['spatial'], a.obsm['spatial'])
    with pytest.raises(ValueError, match='conflicts'):
        read_visium_hd(root, sample_id='hd', bin_size=2)


@pytest.mark.skipif(importlib.util.find_spec('pyarrow') is None, reason='pyarrow not installed; CSV explicitly supported')
def test_hd_parquet(tmp_path):
    root = fixture_10x(tmp_path / 'square_002um')
    pd.read_csv(root / 'spatial/tissue_positions.csv', keep_default_na=False).to_parquet(root / 'spatial/tissue_positions.parquet')
    a = read_visium_hd(root, sample_id='hd')
    assert a.X.sum() == 6
    np.testing.assert_array_equal(a.obsm['spatial'][1], [200, 20])


def test_missing_pyarrow_explicit_error(tmp_path, monkeypatch):
    from sctidy.io import spatial_io
    root = fixture_10x(tmp_path / 'square_016um')
    (root / 'spatial/tissue_positions.parquet').touch()
    monkeypatch.setattr(spatial_io.importlib.util, 'find_spec', lambda name: None)
    with pytest.raises(ImportError, match='pyarrow'):
        read_visium_hd(root, sample_id='hd')


@pytest.mark.parametrize('suffix,count', [('.gem', 'MIDCount'), ('.gem.gz', 'MIDCounts'), ('.gem', 'UMICount')])
def test_gem_sparse_bins_roundtrip(tmp_path, suffix, count):
    path = gem(tmp_path / ('test' + suffix), count)
    before = path.read_bytes()
    a = read_stereoseq(path, sample_id='st', bin_size=2)
    assert sparse.issparse(a.X) and a.X.sum() == 6
    assert a.obs['bin_x'].tolist() == [-1, 0, 1]
    np.testing.assert_array_equal(a.obsm['spatial'], [[-2, 0], [0, 0], [2, 0]])
    assert a.adata[a.obs['bin_x'] == 0, 'shared'].X.sum() == 3
    # Seurat feature names: geneName made unique, a missing name -> geneID; IDs in var['gene_ids']
    assert list(a.var_names) == ['NA', 'shared', 'shared.1']
    assert list(a.var['gene_ids']) == ['NA', 'g1', 'g2']
    assert pd.isna(a.var.loc['NA', 'gene_name'])
    assert a.var.loc['shared', 'gene_name'] == a.var.loc['shared.1', 'gene_name'] == 'shared'
    assert a.uns['spatial']['st']['metadata']['physical_unit'] == 'unknown'
    a.write_h5ad(tmp_path / 'gem.h5ad')
    restored = ad.read_h5ad(tmp_path / 'gem.h5ad')
    assert pd.isna(restored.var.loc['NA', 'gene_name'])
    assert restored.X.sum() == 6 and path.read_bytes() == before
    physical = read_stereoseq(path, sample_id='st', bin_size=2, lattice_pitch=.5,
                              lattice_pitch_unit='micrometer', y_direction='down', origin='chip lattice origin')
    assert physical.uns['spatial']['st']['metadata']['physical_bin_size'] == 1


@pytest.mark.parametrize('replacement', ['-1', '1.5', 'nan', '', 'inf'])
def test_bad_gem_counts(tmp_path, replacement):
    p = tmp_path / 'bad.gem'
    p.write_text(f'geneID\tx\ty\tMIDCount\ng\t0\t0\t{replacement}\n')
    with pytest.raises((ValueError, TypeError)):
        read_stereoseq(p, sample_id='s', bin_size=2)


@pytest.mark.parametrize('body', [
    'geneID\tx\ty\tMIDCount\tMIDCount\ng\t0\t0\t1\t1\n',
    'geneID\tx\ty\tMIDCount\tUMICount\ng\t0\t0\t1\t1\n',
    'geneID\tx\ty\tMIDCount\ng\t0\t0\n',
    'geneID\tx\ty\tMIDCount\ng\t\t0\t1\n',
    'geneID\tx\ty\tMIDCount\ng\t0.1\t0\t1\n',
    'geneID\tx\ty\tMIDCount\n\t0\t0\t1\n',
    'geneID\tgeneName\tx\ty\tMIDCount\ng\ta\t0\t0\t1\ng\tb\t1\t0\t1\n',
])
def test_malformed_gem(tmp_path, body):
    p = tmp_path / 'bad.gem'
    p.write_text(body)
    with pytest.raises(ValueError):
        read_stereoseq(p, sample_id='s', bin_size=2)


def test_unsupported_and_options(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_stereoseq(tmp_path / 'a.gef', sample_id='s', bin_size=2)
    (tmp_path / 'a.h5').write_bytes(b'')
    with pytest.raises(NotImplementedError):
        read_stereoseq(tmp_path / 'a.h5', sample_id='s', bin_size=2)
    p = tmp_path / 'cell.gem'
    p.write_text('geneID\tx\ty\tMIDCount\tCellID\ng\t0\t0\t1\t1\n')
    with pytest.raises(NotImplementedError):
        read_stereoseq(p, sample_id='s', bin_size=2)
    p = gem(tmp_path / 'test.gem')
    for options in [dict(bin_size=0), dict(bin_size=True), dict(bin_size=2, lattice_pitch=.5),
                    dict(bin_size=2, lattice_pitch=-1, lattice_pitch_unit='um'), dict(bin_size=2, y_direction='auto')]:
        with pytest.raises(ValueError):
            read_stereoseq(p, sample_id='s', **options)


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'nonfinite', 'header', 'fraction', 'empty'])
def test_bad_positions(tmp_path, problem):
    root = fixture_10x(tmp_path / 'outs')
    p = root / 'spatial/tissue_positions.csv'
    frame = pd.read_csv(p, keep_default_na=False)
    if problem == 'missing':
        frame.loc[frame.barcode == 'AA', 'barcode'] = 'WRONG'
    elif problem == 'duplicate':
        frame.loc[1, 'barcode'] = 'NA'
    elif problem == 'nonfinite':
        frame['pxl_row_in_fullres'] = frame['pxl_row_in_fullres'].astype(float)
        frame.loc[1, 'pxl_row_in_fullres'] = np.inf
    elif problem == 'fraction':
        frame['in_tissue'] = .5
    elif problem == 'empty':
        frame.loc[1, 'barcode'] = ''
    else:
        frame = frame.rename(columns={'pxl_row_in_fullres': 'wrong'})
    frame.to_csv(p, index=False)
    with pytest.raises(ValueError):
        read_visium(root, sample_id='s')


@pytest.mark.parametrize('problem', ['negative', 'fraction', 'duplicate_barcode', 'duplicate_feature'])
def test_bad_matrix(tmp_path, problem):
    root = fixture_10x(tmp_path / 'outs')
    folder = root / 'filtered_feature_bc_matrix'
    if problem in ('negative', 'fraction'):
        io.mmwrite(folder / 'matrix.mtx', sparse.coo_matrix([[-1 if problem == 'negative' else .5, 0, 3], [0, 2, 0]]))
    elif problem == 'duplicate_barcode':
        (folder / 'barcodes.tsv').write_text('AA\nAA\nNA\n')
    else:
        (folder / 'features.tsv').write_text('g1\ta\ng1\tb\n')
    with pytest.raises(ValueError):
        read_visium(root, sample_id='s')


def test_image_transform_and_optin(tmp_path):
    from matplotlib.image import imsave
    from sctidy.spatial.spatial_plots import prepare_spatial, plot_spatial
    root = fixture_10x(tmp_path / 'outs')
    folder = root / 'spatial'
    imsave(folder / 'tissue_hires_image.png', np.zeros((20, 40, 3)))
    assert not read_visium(root, sample_id='s').uns['spatial']['s']['images']
    with pytest.raises(FileNotFoundError):
        read_visium(root, sample_id='s', load_images=True)
    (folder / 'scalefactors_json.json').write_text(json.dumps({'tissue_hires_scalef': .1, 'spot_diameter_fullres': 80}))
    a = read_visium(root, sample_id='s', load_images=True)
    entry = a.uns['spatial']['s']
    np.testing.assert_allclose(entry['metadata']['image_extent_fullres'], [-5, 395, -5, 195])
    prepared = prepare_spatial(a, coordinate_key='spatial', features=['g1'], source='layer:counts')
    plot = plot_spatial(prepared, y_direction='down', image=entry['images']['hires'],
                               image_extent=entry['metadata']['image_extent_fullres'])
    fig = plot.draw()
    assert len(fig.axes[0].images) == 1
    plot.save(tmp_path / 'image.png', verbose=False)
    assert (tmp_path / 'image.png').stat().st_size > 0
    a.write_h5ad(tmp_path / 'image.h5ad')
    assert ad.read_h5ad(tmp_path / 'image.h5ad').uns['spatial']['s']['images']['hires'].shape[:2] == (20, 40)


@pytest.mark.parametrize('platform', ['visium', 'hd', 'stereoseq'])
def test_existing_qc_normalize_plot(tmp_path, platform):
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.spatial.spatial_plots import prepare_spatial, plot_spatial
    if platform == 'visium':
        a = read_visium(fixture_10x(tmp_path / 'outs'), sample_id='s')
    elif platform == 'hd':
        a = read_visium_hd(fixture_10x(tmp_path / 'square_008um'), sample_id='s', positions_file='spatial/tissue_positions.csv')
    else:
        a = read_stereoseq(gem(tmp_path / 'test.gem'), sample_id='s', bin_size=2)
    # Toy genes have no biological annotation; preserve unknown flags, not invented negatives.
    for flag in ('mt', 'ribo', 'hb'):
        a.var['qc_' + flag] = pd.array([pd.NA] * a.n_vars, dtype='boolean')
    original = a.copy()
    wrapped = sctidy_object(a)
    qc = wrapped.calculate_qc(source='layer:counts')
    normalized = qc.normalize_log1p(source='layer:counts')
    assert 'lognorm' in normalized.adata.layers
    np.testing.assert_array_equal(normalized.adata.layers['counts'].toarray(), original.X.toarray())
    # 'shared' is a symbol in both the 10x and the Stereo-seq fixtures
    prepared = prepare_spatial(normalized, coordinate_key='spatial', features=['shared'], source='layer:lognorm')
    plot = plot_spatial(prepared, y_direction='down')
    fig = plot.draw()
    assert fig.axes
    plot.save(tmp_path / f'{platform}.png', verbose=False)
    assert (tmp_path / f'{platform}.png').stat().st_size > 0
    np.testing.assert_array_equal(a.X.toarray(), original.X.toarray())
    assert 'lognorm' not in a.layers
    assert a.uns['sctidy'] == original.uns['sctidy']


# --- SAW 8 GEF (synthetic HDF5 laid out like geftools 1.3 output, GEF version 4) ---
STEREO_ROWS = [  # geneID, geneName, x, y, MIDCount (stored lattice coordinates)
    ('g2', 'B', 5, 7, 3), ('g1', 'A', 5, 7, 2), ('g1', 'A', 60, 3, 1), ('g2', 'B', 0, 0, 1),
    ('g3', '', 13, 13, 4), ('g10', 'A', 1, 2, 5), ('g1', 'A', 61, 3, 2)]


def gef(path, rows=STEREO_ROWS, *, min_x=0, min_y=0, bin_type='Bin', cellbin=False, gene_id=True,
        gene_order=None, break_offsets=False):
    order = gene_order or list(dict.fromkeys(r[0] for r in rows))
    genes, expression = [], []
    for gid in order:
        mine = [r for r in rows if r[0] == gid]
        genes.append((gid, mine[0][1], len(expression), len(mine)))
        expression += [(r[2], r[3], r[4]) for r in mine]
    if break_offsets:
        genes[0] = (genes[0][0], genes[0][1], genes[0][2] + 1, genes[0][3])
    gene_dtype = ([('geneID', 'S64')] if gene_id else []) + [('geneName', 'S64'), ('offset', '<u8'), ('count', '<u8')]
    gene_rows = [((g[0].encode(),) if gene_id else ()) + (g[1].encode(), g[2], g[3]) for g in genes]
    with h5py.File(path, 'w') as f:
        f.attrs['version'] = np.array([4], dtype=np.uint32)
        f.attrs['bin_type'] = np.array([bin_type.encode()], dtype='S32')
        f.attrs['omics'] = np.array([b'Transcriptomics'], dtype='S32')
        f.attrs['sn'] = 'SYNTH_A1'
        b1 = f.create_group('geneExp/bin1')
        b1.create_dataset('gene', data=np.array(gene_rows, dtype=gene_dtype))
        e = b1.create_dataset('expression', data=np.array(expression, dtype=[('x', '<i4'), ('y', '<i4'), ('count', '<u4')]))
        e.attrs['minX'] = np.array([min_x], dtype=np.int32); e.attrs['minY'] = np.array([min_y], dtype=np.int32)
        e.attrs['resolution'] = np.array([500], dtype=np.uint32)
        if cellbin:
            f.create_group('cellBin')
    return path


def gem_from_rows(path, rows=STEREO_ROWS, *, offset_x=None, offset_y=None, header=True, exon=True):
    lines = ['#FileFormat=GEMv0.2', '#BinType=Bin', '#BinSize=1'] if header else []
    if offset_x is not None: lines += [f'#OffsetX={offset_x}', f'#OffsetY={offset_y}']
    lines.append('geneID\tgeneName\tx\ty\tMIDCount' + ('\tExonCount' if exon else ''))
    lines += ['\t'.join(map(str, r)) + ('\t0' if exon else '') for r in rows]
    text = '\n'.join(lines) + '\n'
    if str(path).endswith('.gz'):
        with gzip.open(path, 'wt') as fh: fh.write(text)
    else:
        path.write_text(text)
    return path


def assert_same_stereo(a, b):
    assert a.shape == b.shape and a.X.dtype == b.X.dtype == np.int64
    assert (a.X != b.X).nnz == 0 and (a.layers['counts'] != b.layers['counts']).nnz == 0
    assert list(a.obs_names) == list(b.obs_names) and list(a.var_names) == list(b.var_names)
    assert list(a.var['gene_name']) == list(b.var['gene_name'])
    assert list(a.var['gene_ids']) == list(b.var['gene_ids'])
    np.testing.assert_array_equal(a.obsm['spatial'], b.obsm['spatial'])
    pd.testing.assert_frame_equal(a.obs, b.obs)


@pytest.mark.parametrize('bin_size', [1, 2, 7, 50])
@pytest.mark.parametrize('offset', [(0, 0), (1000, 2000)])
def test_gef_matches_gem(tmp_path, bin_size, offset):
    g = gef(tmp_path / 'm.tissue.gef', min_x=offset[0], min_y=offset[1],
            gene_order=['g10', 'g3', 'g2', 'g1'])
    for suffix in ('.gem', '.gem.gz'):
        m = gem_from_rows(tmp_path / ('m.tissue' + suffix), offset_x=offset[0], offset_y=offset[1])
        a = read_stereoseq(g, sample_id='st', bin_size=bin_size)
        b = read_stereoseq(m, sample_id='st', bin_size=bin_size)
        assert_same_stereo(a, b)
    assert a.X.sum() == sum(r[4] for r in STEREO_ROWS)
    assert list(a.var_names) == ['A', 'A.1', 'B', 'g3']
    assert list(a.var['gene_ids']) == ['g1', 'g10', 'g2', 'g3']
    assert list(a.var['gene_name']) == ['A', 'A', 'B', None]
    meta = a.uns['spatial']['st']['metadata']
    assert (meta['offset_x'], meta['offset_y']) == offset


def test_gef_offset_gives_absolute_bins(tmp_path):
    a = read_stereoseq(gef(tmp_path / 'o.gef', min_x=1000, min_y=2000), sample_id='s', bin_size=1)
    assert 's:1060_2003' in a.obs_names and a.obs['bin_x'].min() == 1000 and a.obs['bin_y'].min() == 2000
    np.testing.assert_array_equal(a.adata[['s:1005_2007']].obsm['spatial'], [[1005, 2007]])
    assert a.adata[['s:1005_2007']].X.sum() == 5
    b = read_stereoseq(gef(tmp_path / 'o2.gef', min_x=1000, min_y=2000), sample_id='s', bin_size=50)
    # floor((x + 1000) / 50), floor((y + 2000) / 50)
    assert list(b.obs_names) == ['s:20_40', 's:21_40'] and b.X.sum() == 18
    np.testing.assert_array_equal(b.obsm['spatial'], [[1000, 2000], [1050, 2000]])
    plain = read_stereoseq(gem_from_rows(tmp_path / 'p.gem'), sample_id='s', bin_size=1)
    assert plain.obs['bin_x'].min() == 0 and plain.uns['spatial']['s']['metadata']['offset_x'] == 0


@pytest.mark.parametrize('problem', ['cellbin', 'celltype', 'no_gene_id', 'partition', 'empty_id', 'names',
                                     'no_bin1', 'gem_binsize', 'gem_celltype'])
def test_gef_and_gem_validation(tmp_path, problem):
    expected = NotImplementedError if problem in ('cellbin', 'celltype', 'no_gene_id', 'gem_binsize', 'gem_celltype') else ValueError
    if problem == 'cellbin': p = gef(tmp_path / 'c.gef', cellbin=True)
    elif problem == 'celltype': p = gef(tmp_path / 'c.gef', bin_type='CellBin')
    elif problem == 'no_gene_id': p = gef(tmp_path / 'c.gef', gene_id=False)
    elif problem == 'partition': p = gef(tmp_path / 'c.gef', break_offsets=True)
    elif problem == 'empty_id': p = gef(tmp_path / 'c.gef', rows=[('', 'A', 0, 0, 1)])
    elif problem == 'names':
        p = gef(tmp_path / 'c.gef', rows=[('g1', 'A', 0, 0, 1), ('g2', 'B', 0, 1, 1)])
        with h5py.File(p, 'r+') as f:  # one geneID listed twice with two different names
            table = f['geneExp/bin1/gene'][:]; table['geneID'][1] = b'g1'; f['geneExp/bin1/gene'][...] = table
    elif problem == 'no_bin1':
        p = tmp_path / 'c.gef'
        with h5py.File(p, 'w') as f: f.create_group('geneExp/bin50')
    elif problem == 'gem_binsize':
        p = tmp_path / 'c.gem'; p.write_text('#BinSize=50\ngeneID\tx\ty\tMIDCount\ng\t0\t0\t1\n')
    else:
        p = tmp_path / 'c.gem'; p.write_text('#BinType=CellBin\ngeneID\tx\ty\tMIDCount\ng\t0\t0\t1\n')
    with pytest.raises(expected):
        read_stereoseq(p, sample_id='s', bin_size=1)
