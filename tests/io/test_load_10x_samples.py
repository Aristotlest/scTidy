"""load_10x_samples vs the unchanged r_scripts/load_10x_samples.R (Seurat Read10X/CreateSeuratObject).

Synthetic 10x directories cover: gzipped 3-column features with two feature types, duplicated and
``NA`` symbols (``make.unique`` / Read10X replacement), an underscore in a gene name, an
uncompressed 2-column ``genes.tsv``, and a gene whose ``min_cells`` decision depends on the
SeuratObject order (cells filtered by ``min_features`` first).
"""
import gzip
import json
import os
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from tests import _paths
from sctidy.io.object_io import _r_make_unique, load_samples
from sctidy.core.tidy_object import sctidy_object

R_DIR = Path(_paths.R_SCRIPTS_DIR)
HAVE_R = (os.path.exists(_paths.RSCRIPT) and (R_DIR / 'load_10x_samples.R').is_file()
          and (R_DIR / 'split_seurat_by_ident.R').is_file())

R_ORACLE = r'''
a <- commandArgs(TRUE)
suppressPackageStartupMessages({library(jsonlite); library(Seurat); library(Matrix)})
e <- new.env()
sys.source(file.path(a[1], "split_seurat_by_ident.R"), envir = e)
sys.source(file.path(a[1], "load_10x_samples.R"), envir = e)
paths <- c(S1 = a[2], S2 = a[3])
lst <- suppressMessages(suppressWarnings(e$load_10x_samples(paths, species = "hsa",
    min_cells = as.numeric(a[5]), min_features = as.numeric(a[6]))))
num <- function(v) ifelse(is.na(v), "NA", sprintf("%.17g", v))
out <- lapply(lst, function(o) {
  m <- as(LayerData(o, layer = "counts"), "TsparseMatrix")
  md <- o[[]]
  list(cells = colnames(o), genes = rownames(o), i = m@i, j = m@j, x = m@x,
       sample = as.character(md$sample), orig = as.character(md$orig.ident),
       nCount = num(md$nCount_RNA), nFeature = num(md$nFeature_RNA),
       pct_mt = num(md$pct_mt), pct_hb = num(md$pct_hb), pct_rb = num(md$pct_rb))
})
writeLines(toJSON(out, auto_unbox = FALSE, digits = NA), a[4])
'''


def _write_10x(directory, counts, features, barcodes, gz):
    directory.mkdir(parents=True)
    opener = (lambda p: gzip.open(p, 'wb')) if gz else (lambda p: open(p, 'wb'))
    suffix = '.gz' if gz else ''
    with opener(directory / f'matrix.mtx{suffix}') as handle:
        io.mmwrite(handle, sparse.coo_matrix(counts), field='integer')
    name = 'features.tsv' if features.shape[1] == 3 else 'genes.tsv'
    with opener(directory / f'{name}{suffix}') as handle:
        handle.write(features.to_csv(sep='\t', header=False, index=False).encode())
    with opener(directory / f'barcodes.tsv{suffix}') as handle:
        handle.write(('\n'.join(barcodes) + '\n').encode())


def _fixture(root):
    rng = np.random.default_rng(11)
    symbols = ['MT-CO1', 'MT-ND1', 'HBB', 'HBA1', 'HBP1', 'RPS3', 'RPL5', 'ACTB', 'GAPDH', 'DUP',
               'DUP', 'DUP.1', 'NA', 'A_B', 'CD3E', 'LYZ', 'EDGE', 'RARE'] + [f'G{i}' for i in range(22)]
    n_genes, n_cells = len(symbols), 30
    lam = rng.gamma(1.0, 1.5, n_genes)
    counts = rng.poisson(lam[:, None] * rng.uniform(.3, 2., n_cells)[None, :]).astype(np.int64)
    counts[:, :3] = 0
    counts[[7, 8], :3] = 1                      # cells 0-2 detect <= 3 genes -> removed (min_features=4)
    edge = symbols.index('EDGE')
    counts[edge] = 0
    counts[edge, [0, 5]] = 4                    # detected in 2 cells, one of them removed
    counts[symbols.index('RARE')] = 0
    counts[symbols.index('RARE'), [4, 6]] = 2   # detected in 2 retained cells -> kept
    ids = [f'ENSG{i:05d}' for i in range(n_genes)]
    s1 = pd.DataFrame({'id': ids + ['ADT1', 'ADT2'], 'symbol': symbols + ['CD3', 'CD4'],
                       'type': ['Gene Expression'] * n_genes + ['Antibody Capture'] * 2})
    adt = rng.poisson(20, (2, n_cells))
    bc1 = [f'AAAC{i:04d}-1' for i in range(n_cells)]
    _write_10x(root / 'S1', np.vstack([counts, adt]), s1, bc1, gz=True)
    s2_counts = counts[:, ::-1].copy()
    s2 = pd.DataFrame({'id': ids, 'symbol': symbols})
    bc2 = [f'TTTG{i:04d}-1' for i in range(n_cells)]
    _write_10x(root / 'S2', s2_counts, s2, bc2, gz=False)
    return root / 'S1', root / 'S2'


def test_single_declared_modality_must_match_expression_type(tmp_path):
    path = tmp_path / 'filtered_feature_bc_matrix'
    features = pd.DataFrame([['f1', 'A', 'Antibody Capture'], ['f2', 'B', 'Antibody Capture']])
    _write_10x(path, np.array([[1, 2], [3, 4]]), features, ['001', '002'], gz=False)
    options = dict(platform='10x_chromium', min_cells=0, min_features=0, add_qc_metrics=False)
    with pytest.raises(ValueError, match='Gene Expression'):
        load_samples({'s': path}, **options, species='human')
    features[2] = 'Custom RNA'
    features.to_csv(path / 'features.tsv', sep='\t', index=False, header=False)
    samples = load_samples({'s': path}, gene_expression_name='Custom RNA', **options, species='human')
    assert samples['s'].obs['nCount_RNA'].tolist() == [4, 6]


def test_r_make_unique():
    assert _r_make_unique(['a', 'a', 'a.1', 'b', 'a']) == ['a', 'a.2', 'a.1', 'b', 'a.3']


@pytest.mark.skipif(not HAVE_R, reason='reference R or r_scripts missing')
@pytest.mark.parametrize('min_cells,min_features', [(2, 4), (0, 0)])
def test_matches_r_load_10x_samples(tmp_path, min_cells, min_features):
    s1, s2 = _fixture(tmp_path / 'data')
    script = tmp_path / 'oracle.R'
    script.write_text(R_ORACLE)
    out = tmp_path / 'out.json'
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(R_DIR), str(s1), str(s2),
                           str(out), str(min_cells), str(min_features)], capture_output=True, text=True,
                          env=_paths.r_env())
    assert proc.returncode == 0, proc.stderr[-3000:]
    want = json.loads(out.read_text())
    got = load_samples({'S1': s1, 'S2': s2}, platform='10x_chromium', species='human', min_cells=min_cells,
                           min_features=min_features)
    assert list(got) == ['S1', 'S2'] == list(want)
    assert all(isinstance(obj, sctidy_object) for obj in got.values())   # default return_type='object'
    got = {sample: obj.adata for sample, obj in got.items()}
    for sample, a in got.items():
        w = want[sample]
        assert a.obs_names.tolist() == w['cells']
        assert a.var_names.tolist() == w['genes']
        ref = sparse.coo_matrix((w['x'], (w['i'], w['j'])), shape=(len(w['genes']), len(w['cells'])))
        np.testing.assert_array_equal(a.X.toarray(), ref.toarray().T)
        np.testing.assert_array_equal(a.layers['counts'].toarray(), ref.toarray().T)
        assert (a.obs['sample_id'] == sample).all() and set(w['sample']) == set(w['orig']) == {sample}
        np.testing.assert_array_equal(a.obs['nCount_RNA'], np.array(w['nCount'], dtype=float))
        np.testing.assert_array_equal(a.obs['nFeature_RNA'], np.array(w['nFeature'], dtype=float))
        for col in ('pct_mt', 'pct_hb', 'pct_rb'):
            exp = np.array([np.nan if v == 'NA' else float(v) for v in w[col]])
            np.testing.assert_allclose(a.obs[col], exp, rtol=1e-14, atol=0, equal_nan=True)
    if min_features:
        assert 'EDGE' not in got['S1'].var_names and 'RARE' in got['S1'].var_names
        assert got['S1'].n_obs == 27
    assert {'DUP', 'DUP.2', 'DUP.1', 'ENSG00012', 'A-B'} <= set(got['S1'].var_names)


def test_inputs_and_errors(tmp_path):
    s1, s2 = _fixture(tmp_path / 'data')
    by_name = load_samples([s1, s2], platform='10x_chromium', species='human', add_qc_metrics=False, sample_column='donor',
                               min_features=0, return_type='anndata')
    assert list(by_name) == ['S1', 'S2']
    assert all(isinstance(a, ad.AnnData) for a in by_name.values())
    objects = load_samples([s1, s2], platform='10x_chromium', species='human', add_qc_metrics=False, sample_column='donor',
                               min_features=0)
    for sample, obj in objects.items():
        assert isinstance(obj, sctidy_object)
        a = by_name[sample]
        assert obj.adata.obs.equals(a.obs) and obj.adata.var_names.equals(a.var_names)
        assert (obj.adata.layers['counts'] != a.layers['counts']).nnz == 0
    with pytest.raises(ValueError, match='return_type'):
        load_samples([s1], platform='10x_chromium', species='human', return_type='AnnData')
    assert list(by_name['S1'].obs.columns) == ['donor', 'nCount_RNA', 'nFeature_RNA']
    assert by_name['S1'].uns['sctidy']['defaults']['source'] == 'layer:counts'
    with pytest.raises(ValueError, match='unique'):
        load_samples({'S1': s1, ' ': s2}, platform='10x_chromium', species='human')
    with pytest.raises(ValueError, match='not found'):
        load_samples({'S1': tmp_path / 'nope'}, platform='10x_chromium', species='human')
    with pytest.raises(ValueError, match='min_cells'):
        load_samples([s1], platform='10x_chromium', species='human', min_cells=-1)
    with pytest.raises(ValueError, match='Gene Expression'):
        load_samples([s1], platform='10x_chromium', species='human', gene_expression_name='Gene Expression ')
    with pytest.raises(ValueError, match='no cells left'):
        load_samples([s1], platform='10x_chromium', species='human', min_features=10_000)
    with pytest.raises(TypeError):
        load_samples(str(s1), platform='10x_chromium', species='human')


def test_matrix_raw_keeps_every_droplet_and_gene(tmp_path):
    s1, _ = _fixture(tmp_path / 'data')
    import shutil
    raw_dir = tmp_path / 'S1' / 'outs' / 'raw_feature_bc_matrix'
    shutil.copytree(s1, raw_dir)
    filtered_dir = tmp_path / 'S1' / 'outs' / 'filtered_feature_bc_matrix'
    shutil.copytree(s1, filtered_dir)
    full = load_samples({'S1': s1}, platform='10x_chromium', species='human', min_cells=0, min_features=0,
                            add_qc_metrics=False)['S1']
    raw = load_samples({'S1': raw_dir}, platform='10x_chromium', matrix='raw', species='human', add_qc_metrics=False)['S1']
    assert raw.adata.shape == full.adata.shape
    assert (raw.adata.layers['counts'] != full.adata.layers['counts']).nnz == 0
    record = raw.adata.uns['sctidy']['import']
    assert (record['matrix'], record['min_cells'], record['min_features']) == ('raw', 0, 0)
    cells = load_samples({'S1': filtered_dir}, platform='10x_chromium', species='human', min_cells=2, min_features=4,
                             add_qc_metrics=False)['S1']
    record = cells.adata.uns['sctidy']['import']
    assert (record['matrix'], record['min_cells'], record['min_features']) == ('filtered', 2, 4)
    with pytest.raises(ValueError, match='no cells left'):       # filtered defaults 3 / 200
        load_samples({'S1': filtered_dir}, platform='10x_chromium', species='human')
    with pytest.raises(ValueError, match="matrix='raw' keeps every droplet"):
        load_samples({'S1': raw_dir}, platform='10x_chromium', matrix='raw', species='human', min_features=200)
    with pytest.raises(ValueError, match="pass matrix='raw'"):
        load_samples({'S1': raw_dir}, platform='10x_chromium', species='human')
    with pytest.raises(ValueError, match='holds the filtered'):
        load_samples({'S1': filtered_dir}, platform='10x_chromium', matrix='raw', species='human')
    legacy = load_samples({'S1': raw_dir}, platform='10x_chromium', species='human', min_cells=0, min_features=0,
                              add_qc_metrics=False)['S1']                # previous raw read
    assert legacy.adata.uns['sctidy']['import']['matrix'] == 'raw'
    assert (legacy.adata.layers['counts'] != raw.adata.layers['counts']).nnz == 0
    with pytest.raises(ValueError, match='matrix must be'):
        load_samples({'S1': s1}, platform='10x_chromium', matrix='all', species='human')


# ---------------------------------------------------------------- platforms and vendor layouts
def _small_matrix(directory, barcodes, *, h5=None):
    """Two genes (one with symbol NA) x len(barcodes) cells, as MTX directory or Cell Ranger H5."""
    counts = np.array([[1, 0, 2, 5][:len(barcodes)], [0, 3, 1, 4][:len(barcodes)]], dtype=np.int64)
    features = pd.DataFrame({'id': ['ENSG1', 'ENSG2'], 'symbol': ['MT-CO1', 'NA'],
                             'type': ['Gene Expression'] * 2})
    if h5 is None:
        _write_10x(directory, counts, features, barcodes, gz=False)
        return directory
    import h5py
    m = sparse.csc_matrix(counts)
    h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5, 'w') as handle:
        g = handle.create_group('matrix')
        for name, value in (('data', m.data), ('indices', m.indices), ('indptr', m.indptr), ('shape', m.shape)):
            g.create_dataset(name, data=value)
        g.create_dataset('barcodes', data=np.asarray(barcodes, dtype='S'))
        f = g.create_group('features')
        for name, column in (('id', 'id'), ('name', 'symbol'), ('feature_type', 'type')):
            f.create_dataset(name, data=np.asarray(features[column].tolist(), dtype='S'))
    return h5


def _read(path, **kw):
    kw = {'add_qc_metrics': False, 'return_type': 'anndata', 'min_cells': 0, 'min_features': 0,
          'species': 'human', **kw}
    if kw.get('matrix') == 'raw':
        kw.pop('min_cells'); kw.pop('min_features')
    return load_samples({'S1': path}, platform='10x_chromium', **kw)['S1']


def test_cellranger_run_outs_h5_and_mtx_give_the_same_object(tmp_path):
    run = tmp_path / 'run'
    _small_matrix(run / 'outs' / 'filtered_feature_bc_matrix', ['AAAC-1', 'CCCG-1'])
    by_run, by_outs = _read(run), _read(run / 'outs')
    by_dir = _read(run / 'outs' / 'filtered_feature_bc_matrix')
    for a in (by_run, by_outs, by_dir):
        assert a.obs_names.tolist() == ['AAAC-1', 'CCCG-1']
        assert a.var_names.tolist() == ['MT-CO1', 'ENSG2']             # Read10X: NA -> ID
        assert a.var['gene_ids'].tolist() == ['ENSG1', 'ENSG2']
        assert a.obs['sample_id'].tolist() == ['S1', 'S1']
    assert by_run.uns['sctidy']['import']['layout'] == 'cellranger'
    h5 = _small_matrix(None, ['AAAC-1', 'CCCG-1'], h5=run / 'outs' / 'filtered_feature_bc_matrix.h5')
    by_h5 = _read(run)                                                  # the H5 is preferred
    assert by_h5.uns['sctidy']['import']['format'] == '10x-h5'
    assert by_h5.uns['sctidy']['import']['path'] == str(h5.resolve())
    assert by_h5.obs_names.equals(by_run.obs_names) and by_h5.var_names.equals(by_run.var_names)
    assert (by_h5.X != by_run.X).nnz == 0
    assert _read(h5).var_names.equals(by_run.var_names)


def test_starsolo_layout_gets_the_cellranger_suffix(tmp_path):
    gene = tmp_path / 'solo' / 'Solo.out' / 'Gene'
    _small_matrix(gene / 'filtered', ['AAAC', 'CCCG'])
    _small_matrix(gene / 'raw', ['GGGT', 'AAAC', 'CCCG', 'TTTA'])
    for path in (tmp_path / 'solo', tmp_path / 'solo' / 'Solo.out', gene, gene / 'filtered'):
        a = _read(path)
        assert a.obs_names.tolist() == ['AAAC-1', 'CCCG-1']
        assert a.obs['original_barcode'].tolist() == ['AAAC', 'CCCG']
        assert a.uns['sctidy']['import']['layout'] == 'starsolo'
    raw = _read(tmp_path / 'solo', matrix='raw')
    assert raw.obs_names.tolist() == ['GGGT-1', 'AAAC-1', 'CCCG-1', 'TTTA-1']
    assert raw.uns['sctidy']['import']['matrix'] == 'raw'


def test_platform_is_required_and_checked(tmp_path):
    s1 = _small_matrix(tmp_path / 'S1', ['AAAC-1', 'CCCG-1'])
    with pytest.raises(TypeError, match='platform'):
        load_samples({'S1': s1}, species='human')
    with pytest.raises(ValueError, match="use platform='10x_chromium'"):
        load_samples({'S1': s1}, platform='single_cell', species='human')
    with pytest.raises(ValueError, match='explicitly one of'):
        load_samples({'S1': s1}, platform='10x', species='human')
    with pytest.raises(ValueError, match='reader_options applies only'):
        load_samples({'S1': s1}, platform='10x_chromium', reader_options={'tissue_only': False}, species='human')
    with pytest.raises(ValueError, match="accepts only matrix='filtered'"):
        load_samples({'S1': s1}, platform='visium', matrix='raw', species='human')
    with pytest.raises(ValueError, match='min_cells and min_features apply only'):
        load_samples({'S1': s1}, platform='visium', min_cells=3, species='human')
    with pytest.raises(ValueError, match='cannot set sample_id'):
        load_samples({'S1': s1}, platform='visium', reader_options={'sample_id': 'x'}, species='human')


def test_removed_names_are_gone():
    import sctidy
    import sctidy.io.object_io as object_io
    import sctidy.io.spatial_io as spatial_io
    for name in ('load_10x_samples', 'find_10x_sample_paths'):
        assert not hasattr(object_io, name) and not hasattr(sctidy, name)
    assert not hasattr(spatial_io, 'read_visium_list')


def test_pct_mt_uses_symbols(tmp_path):
    a = load_samples({'S1': _small_matrix(tmp_path / 'S1', ['AAAC-1', 'CCCG-1'])}, platform='10x_chromium',
                     species='human', min_cells=0, min_features=0, return_type='anndata')['S1']
    np.testing.assert_allclose(a.obs['pct_mt'], [100.0, 0.0])


R_MERGE = r'''
a <- commandArgs(TRUE)
suppressPackageStartupMessages({library(jsonlite); library(Seurat); library(Matrix)})
e <- new.env()
sys.source(file.path(a[1], "split_seurat_by_ident.R"), envir = e)
sys.source(file.path(a[1], "load_10x_samples.R"), envir = e)
lst <- suppressMessages(suppressWarnings(e$load_10x_samples(c(S1 = a[2], S2 = a[3]),
    species = "hsa", min_cells = 3, min_features = 4)))
# the merge call of r_scripts/run_seurat_integration.R
m <- merge(x = lst[[1]], y = lst[-1], add.cell.ids = names(lst), project = "merged", merge.data = FALSE)
m[["RNA"]] <- SeuratObject::JoinLayers(m[["RNA"]])
x <- as(LayerData(m, layer = "counts"), "TsparseMatrix")
per <- lapply(lst, rownames)
writeLines(toJSON(list(genes = rownames(m), cells = colnames(m), i = x@i, j = x@j, x = x@x,
                       per_sample = per), auto_unbox = FALSE, digits = NA), a[4])
'''


@pytest.mark.skipif(not HAVE_R, reason='reference R or r_scripts missing')
def test_sample_merge_matches_seurat_merge(tmp_path):
    """Samples filtered by min_cells hold different genes; the merge must equal Seurat merge."""
    from sctidy.workflows.samples_workflow import _merge_samples
    s1, s2 = _fixture(tmp_path / 'data')
    # make the per-sample gene sets differ: S2 detects 'EDGE' in 3+ cells, S1 only in 2
    s2_dir = tmp_path / 'data2' / 'S2'
    counts = io.mmread(gzip.open(s1 / 'matrix.mtx.gz')).toarray()[:40, ::-1].copy()
    features = pd.read_csv(gzip.open(s1 / 'features.tsv.gz'), sep='\t', header=None,
                           keep_default_na=False).iloc[:40, :2]
    edge, rare = 16, 17
    counts[edge, :6] = 3
    counts[rare] = 0                                # S2 lacks RARE entirely
    _write_10x(s2_dir, counts, features, [f'TTTG{i:04d}-1' for i in range(counts.shape[1])], gz=False)
    script = tmp_path / 'merge.R'
    script.write_text(R_MERGE)
    out = tmp_path / 'merge.json'
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(R_DIR), str(s1), str(s2_dir),
                           str(out)], capture_output=True, text=True, env=_paths.r_env())
    assert proc.returncode == 0, proc.stderr[-3000:]
    want = json.loads(out.read_text())
    samples = load_samples({'S1': s1, 'S2': s2_dir}, platform='10x_chromium', species='human',
                           min_cells=3, min_features=4)
    per = {k: v.adata.var_names.tolist() for k, v in samples.items()}
    assert per == want['per_sample'] and per['S1'] != per['S2']      # the gene sets differ
    merged = _merge_samples(samples, 'sample_id')
    assert merged.var_names.tolist() == want['genes']
    assert merged.obs_names.tolist() == want['cells']
    ref = sparse.coo_matrix((want['x'], (want['i'], want['j'])),
                            shape=(len(want['genes']), len(want['cells']))).toarray().T
    np.testing.assert_array_equal(merged.layers['counts'].toarray(), ref)
