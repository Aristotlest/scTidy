'''Oracle tests: seurat_v3 HVG vs Seurat 6.0.1 FindVariableFeatures("vst").

Fixtures: benchmarks/seurat_vst (exporter.R) built on the seurat_cell_cycle counts
plus one constant feature CONST00. Statistics agree to ~1e-14; exact rank order is
not asserted because R breaks near-ties (identical count patterns) differently.
'''
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from sctidy.pp import scanpy_workflow as w
from sctidy.workflows import samples_workflow as sub

ROOT = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures'
SRC = ROOT / 'seurat_cell_cycle' / 'fixture'
ORA = ROOT / 'seurat_vst' / 'fixture'
N_TOP = 200


def _adata():
    counts = sparse.csr_matrix(io.mmread(SRC / 'counts.mtx'))
    genes = (SRC / 'genes.txt').read_text().split()
    cells = pd.read_csv(SRC / 'cells.tsv', sep='\t')
    x = sparse.vstack([counts, sparse.csr_matrix(np.full((1, counts.shape[1]), 3.0))]).T.tocsr()
    a = ad.AnnData(x.astype(np.int64), obs=pd.DataFrame({'sample': cells['sample'].values}, index=cells['cell'].values),
                   var=pd.DataFrame(index=genes + ['CONST00']))
    a.layers['counts'] = a.X.copy()
    a.uns['sctidy'] = {'species': 'human'}
    return a


def _oracle(case):
    return pd.read_csv(ORA / f'vst_{case}.tsv', sep='\t', index_col=0, float_precision='round_trip')


def _check(var, o, prefix=''):
    flag = var[prefix + 'highly_variable'].to_numpy()
    assert set(var.index[flag]) == set(o.index[o['variable'].to_numpy()])
    nc = (o['variance'].to_numpy() > 0)
    for col, ref in (('means', 'mean'), ('variances', 'variance'), ('variances_norm', 'variance.standardized')):
        got = var[prefix + col].to_numpy()[nc]
        np.testing.assert_allclose(got, o[ref].to_numpy()[nc], rtol=1e-9, atol=0)
    assert (var[prefix + 'variances_norm'].to_numpy()[~nc] == 0).all()


def test_select_highly_variable_seurat_matches_vst():
    a = w.select_highly_variable(_adata(), source='layer:counts', route='seurat', n_top_genes=N_TOP)
    _check(a.var, _oracle('all'))


def _rerun(a, **kw):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sub.rerun_subclustering(a, groupby='sample', groups=['A'], source='layer:counts',
                                       batch_column='sample', resolutions=(0.3,),
                                       variable_feature_count=N_TOP, dims=10, **kw)


def test_rerun_seurat_uses_subset_counts_and_matches_vst():
    a = _adata()
    b = _rerun(a)                                  # default workflow: Seurat route
    assert b.n_obs == int((a.obs['sample'] == 'A').sum())
    _check(b.var, _oracle('A_only'))
    assert b.uns['hvg']['route'] == 'seurat' and b.uns['hvg']['scanpy_flavor'] == 'seurat_v3'


def test_rerun_hvg_follows_the_workflow():
    from sctidy.workflows.samples_workflow import set_workflow
    b = _rerun(set_workflow(_adata(), 'scanpy_default'))
    assert b.uns['hvg']['route'] == 'scanpy'
    assert 'dispersions_norm' in b.var and 'variances_norm' not in b.var
    with pytest.raises(ValueError, match='route'):
        _rerun(_adata(), route='vst')
