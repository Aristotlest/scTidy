"""find_all_markers / find_all_cluster_markers: source=None from the source registry; synthetic data only.

Case 1 is the scTidy upstream (normalize_log1p -> layers['lognorm']); case 2 a Seurat object
written by the reference R (NormalizeData -> layers['data'] on import).
"""
from tests import _paths
import os
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.markers import find_all_cluster_markers, find_all_markers
from sctidy.core.tidy_object import sctidy_object
from sctidy.pp.scanpy_workflow import normalize_log1p

pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')


def _loaded(n=120, genes=40, seed=0):
    """Counts as the loaders leave them: X and layers['counts'], both registered as counts."""
    rng = np.random.default_rng(seed)
    group = np.repeat(['a', 'b', 'c'], n // 3)
    rate = np.ones((n, genes))
    rate[group == 'a', :5] = 6
    rate[group == 'b', 5:10] = 6
    counts = sparse.csr_matrix(rng.poisson(rate).astype(np.int64))
    a = ad.AnnData(counts.copy(), obs=pd.DataFrame({'cl': pd.Categorical(group)},
                                                  index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=[f'G{i}' for i in range(genes)]))
    a.layers['counts'] = counts.copy()
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts', 'location': 'X', 'id': 'X'},
                                   'layer:counts': {'kind': 'counts', 'location': 'layer',
                                                    'key': 'counts', 'id': 'layer:counts'}},
                       'schema_version': '1.0'}
    return a


def _normalized(**kwargs):
    return normalize_log1p(_loaded(), source='layer:counts', **kwargs)


@pytest.mark.parametrize('route', ['seurat', 'scanpy'])
def test_upstream_lognorm_is_picked_and_gives_the_explicit_result(route):
    a = _normalized()
    auto = find_all_markers(a, groupby='cl', route=route)
    explicit = find_all_markers(a, source='layer:lognorm', groupby='cl', route=route)
    pd.testing.assert_frame_equal(auto, explicit)
    assert auto.attrs['source'] == 'layer:lognorm' and len(auto)
    method = sctidy_object(a).find_all_markers(groupby='cl', route=route)
    pd.testing.assert_frame_equal(method, explicit)


@pytest.mark.parametrize('source', ['X', 'layer:counts'])
def test_sources_registered_as_counts_raise(source):
    with pytest.raises(ValueError, match=r"registered as raw counts.*registered log1p_normalized source: layer:lognorm"):
        find_all_markers(_normalized(), source=source, groupby='cl')
    with pytest.raises(ValueError, match='registered as raw counts'):
        find_all_cluster_markers(_normalized(), source=source, groupby='cl')
    with pytest.raises(ValueError, match=r'registered as raw counts; this function needs natural-log1p '
                                         r'normalized values$'):
        find_all_markers(_loaded(), source=source, groupby='cl')


def test_layer_preferred_over_x_with_the_same_normalization():
    a = _normalized(set_x=True)
    assert a.uns['sctidy']['sources']['X']['kind'] == 'log1p_normalized'
    assert find_all_markers(a, groupby='cl').attrs['source'] == 'layer:lognorm'


def test_no_or_several_registered_sources_raise_and_unregistered_explicit_runs():
    with pytest.raises(ValueError, match="there is none; pass source explicitly"):
        find_all_markers(_loaded(), groupby='cl')
    plain = _normalized()
    del plain.uns['sctidy']
    with pytest.raises(ValueError, match='there is none'):
        find_all_markers(plain, groupby='cl')
    assert len(find_all_markers(plain, source='layer:lognorm', groupby='cl'))   # as before
    two = normalize_log1p(_normalized(), source='layer:counts', layer='lognorm2')
    with pytest.raises(ValueError, match=r"several sources are registered as kind='log1p_normalized' "
                                         r'\(layer:lognorm, layer:lognorm2\)'):
        find_all_markers(two, groupby='cl')
    # A registered layer that was removed does not count.
    gone = _normalized()
    del gone.layers['lognorm']
    with pytest.raises(ValueError, match='there is none'):
        find_all_markers(gone, groupby='cl')


def test_find_all_cluster_markers_resolves_the_same_source():
    a = _normalized()
    kwargs = dict(groupby='cl', max_cells_per_ident=None, exclude_ensembl=False)
    auto = find_all_cluster_markers(a, **kwargs)
    explicit = find_all_cluster_markers(a, source='layer:lognorm', **kwargs)
    pd.testing.assert_frame_equal(auto['all_markers'], explicit['all_markers'])
    pd.testing.assert_frame_equal(sctidy_object(a).find_all_cluster_markers(**kwargs)['all_markers'],
                                  explicit['all_markers'])


@pytest.mark.skipif(not os.path.exists(_paths.RSCRIPT), reason='reference R missing')
def test_seurat_object_data_layer_is_picked(tmp_path):
    from sctidy.io.object_io import read_sc_object
    script = tmp_path / 'make.R'
    script.write_text(r'''
    suppressPackageStartupMessages({library(Seurat); library(Matrix)})
    out <- commandArgs(TRUE)[1]
    set.seed(3)
    rate <- matrix(1, 40, 90); rate[1:5, 1:30] <- 6; rate[6:10, 31:60] <- 6
    raw <- matrix(rpois(length(rate), rate), 40, 90,
                  dimnames = list(paste0('G', 1:40), paste0('c', 1:90)))
    s <- CreateSeuratObject(counts = Matrix(raw, sparse = TRUE))
    s <- NormalizeData(s, verbose = FALSE)
    s$cl <- rep(c('a', 'b', 'c'), each = 30)
    saveRDS(s, file.path(out, 'obj.rds'))
    ''', encoding='utf-8')
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', str(script), str(tmp_path)], capture_output=True,
                          text=True, timeout=300, env=_paths.r_env(dict(os.environ, LC_ALL='C')))
    assert proc.returncode == 0, proc.stderr[-2000:]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        obj = read_sc_object(tmp_path / 'obj.rds', rscript=_paths.RSCRIPT, cache_h5ad=False)
    sources = obj._adata.uns['sctidy']['sources']
    assert sources['layer:data']['kind'] == 'log1p_normalized'
    assert sources['X']['kind'] == 'counts'
    auto = obj.find_all_markers(groupby='cl')
    assert auto.attrs['source'] == 'layer:data' and len(auto)
    pd.testing.assert_frame_equal(auto, obj.find_all_markers(source='layer:data', groupby='cl'))
    with pytest.raises(ValueError, match=r'registered as raw counts.*layer:data'):
        obj.find_all_markers(source='X', groupby='cl')
