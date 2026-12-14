"""Raw counts reconstructed from a counts layer holding log-normalized values; synthetic data only."""
from tests import _paths
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.io.object_io import read_sc_object
from sctidy.io.r_object_bridge import _reconstruct_log_normalized

R = _paths.RSCRIPT


def _raw():
    rng = np.random.default_rng(0)
    raw = sparse.random(300, 200, density=.1, format='csr', random_state=1,
                        data_rvs=lambda n: rng.negative_binomial(1, .3, n) + 1.)
    return raw


def _normalized(raw, base, scale_factor=1e4, dtype=np.float64):
    out = raw.copy()
    total = np.asarray(raw.sum(axis=1)).ravel()
    values = np.log1p(raw.data * np.repeat(scale_factor / total, np.diff(raw.indptr))) / np.log(base)
    out.data = values.astype(dtype).astype(np.float64)
    return out


@pytest.mark.parametrize('base, name', [(np.e, 'e'), (2, '2'), (10, '10')])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_each_log_base_gives_back_the_exact_counts(base, name, dtype):
    raw = _raw()
    counts, info = _reconstruct_log_normalized(_normalized(raw, base, dtype=dtype), step=64)
    np.testing.assert_array_equal(counts, raw.data)
    assert info['base'] == name and info['scale_factor'] == 1e4
    np.testing.assert_array_equal(info['totals'], np.asarray(raw.sum(axis=1)).ravel())


def test_scale_factor_is_identified():
    assert _reconstruct_log_normalized(_normalized(_raw(), np.e, 1e6))[1]['scale_factor'] == 1e6


@pytest.mark.parametrize('transform, reason', [
    (np.sqrt, 'not integers'),
    (np.log1p, 'different scale factors'),               # log1p of raw counts, no normalization
    (lambda v: v * 1e3, 'too large'),                    # not log-transformed
    (lambda v: v - 2, 'negative or nonfinite'),          # centred
])
def test_other_values_are_not_taken_for_counts(transform, reason):
    raw = _raw()
    raw.data = transform(raw.data)
    with pytest.raises(ValueError, match=reason):
        _reconstruct_log_normalized(raw)


@pytest.fixture(scope='module')
def seurat_files(tmp_path_factory):
    root = tmp_path_factory.mktemp('lognorm-counts')
    script = root / 'make.R'
    script.write_text(r'''
    suppressPackageStartupMessages({library(Seurat); library(Matrix)})
    out <- commandArgs(TRUE)[1]
    set.seed(7)
    raw <- matrix(rnbinom(60 * 40, mu = 2, size = 1), 60, 40,
                  dimnames = list(paste0('G', 1:60), paste0('c', 1:40)))
    raw[1, ] <- 1                       # every cell has a count of 1
    write.csv(raw, file.path(out, 'raw.csv'))
    raw <- Matrix(raw, sparse = TRUE)
    stored <- function(base) {
      x <- raw
      x@x <- log1p(x@x / rep(colSums(raw), diff(x@p)) * 1e4) / log(base)
      x
    }
    for (case in c('e', '2', 'sqrt')) {
      v <- if (case == 'sqrt') { x <- raw; x@x <- sqrt(x@x); x } else stored(if (case == 'e') exp(1) else 2)
      s <- suppressWarnings(CreateSeuratObject(counts = v))
      s <- NormalizeData(s, verbose = FALSE)       # normalizes the stored values a second time
      saveRDS(s, file.path(out, paste0(case, '.rds')))
    }
    ''', encoding='utf-8')
    p = subprocess.run([R, '--vanilla', str(script), str(root)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return root


@pytest.mark.parametrize('case, formula', [('e', 'log(1 + counts / total * 10000)'),
                                           ('2', 'log2(1 + counts / total * 10000)')])
def test_seurat_counts_holding_log_normalized_values_are_reconstructed(seurat_files, case, formula):
    raw = pd.read_csv(seurat_files / 'raw.csv', index_col=0)
    with pytest.warns(UserWarning, match='raw counts were reconstructed'):
        obj = read_sc_object(seurat_files / f'{case}.rds', rscript=R, data_layer='data', cache_h5ad=False)
    a = obj._adata
    expected = raw.loc[a.var_names, a.obs_names].to_numpy().T
    np.testing.assert_array_equal(a.layers['counts'].toarray(), expected)
    np.testing.assert_array_equal(a.X.toarray(), expected)
    sources = a.uns['sctidy']['sources']
    assert sources['X']['kind'] == 'counts' and sources['X']['reconstructed_from'] == formula
    assert sources['layer:data']['kind'] == 'log1p_normalized' and sources['layer:data']['target_sum'] == 1e4
    total = expected.sum(axis=1)
    np.testing.assert_allclose(a.layers['data'].toarray(), np.log1p(expected / total[:, None] * 1e4))
    np.testing.assert_array_equal(a.obs['nCount_RNA'], total)
    assert 'nCount_RNA_stored' in a.obs
    record = a.uns['sctidy']['import']['counts_reconstructed']
    assert record['formula'] == formula and record['scale_factor'] == 1e4


def test_seurat_counts_that_are_not_log_normalized_still_raise(seurat_files):
    with pytest.raises(ValueError, match='Counts must be finite, nonnegative integer values.*no log base fits'):
        read_sc_object(seurat_files / 'sqrt.rds', rscript=R, cache_h5ad=False)
