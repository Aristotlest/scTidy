"""Fixture-free contracts for sc_cell_cycle (Seurat AddModuleScore / CellCycleScoring port).

The R reference values were produced by R 4.4.3 (default RNGkind) and are
identical in R 4.6.2 (rechecked 2026-11-27) with:
  set.seed(1); runif(5); rnorm(5); sample.int(100, 10); sample.int(70000, 5); sample.int(1, 1)
  set.seed(12345); rnorm(3)
"""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.pp import cell_cycle as sc_cell_cycle
from sctidy.pp.cell_cycle import CC_GENES_2019, add_module_score, score_cell_cycle, _cut_number
from sctidy._r.random import _RRandom

R_SEED1_RUNIF = [0.26550866314209998, 0.37212389963679016, 0.57285336335189641,
                 0.90820778999477625, 0.2016819310374558]
R_SEED1_RNORM = [1.2724293214294047, 0.41464143445640822, -1.5399500419037095,
                 -0.92856703471353808, -0.2947204467905602]
R_SEED1_SAMPLE100 = [54, 74, 7, 73, 79, 85, 37, 89, 94, 34]
R_SEED1_SAMPLE70000 = [12204, 43809, 36244, 45399, 6519]
R_SEED12345_RNORM = [0.58552881784385558, 0.70946601750952432, -0.10930331468105392]


def test_r_rng_stream_matches_r():
    rng = _RRandom(1)
    assert [rng.unif_rand() for _ in range(5)] == R_SEED1_RUNIF
    np.testing.assert_allclose([rng.norm_rand() for _ in range(5)], R_SEED1_RNORM, rtol=0, atol=1e-15)
    assert [p + 1 for p in rng.sample_int(100, 10)] == R_SEED1_SAMPLE100
    assert [p + 1 for p in rng.sample_int(70000, 5)] == R_SEED1_SAMPLE70000   # >16-bit rbits path
    assert rng.sample_int(1, 1) == [0]
    rng = _RRandom(12345)
    np.testing.assert_allclose([rng.norm_rand() for _ in range(3)], R_SEED12345_RNORM, rtol=0, atol=1e-15)


def test_cut_number_r_semantics():
    # [a, b) intervals with the last interval closed, as cut(..., right=FALSE, include.lowest=TRUE)
    x = np.arange(10, dtype=float)
    assert list(_cut_number(x, 2)) == [1] * 5 + [2] * 5
    with pytest.raises(ValueError, match='bins'):
        _cut_number(np.zeros(10), 3)


def _toy(n_cells=60, seed=0):
    rng = np.random.default_rng(seed)
    genes = list(CC_GENES_2019['s_genes'][:12]) + list(CC_GENES_2019['g2m_genes'][:12]) + \
        [f'G{i}' for i in range(300)]
    x = np.log1p(rng.poisson(rng.gamma(1.0, 1.0, len(genes)), size=(n_cells, len(genes))).astype(float))
    obs = pd.DataFrame({'sample': ['a'] * (n_cells // 2) + ['b'] * (n_cells - n_cells // 2)},
                       index=[f'c{i}' for i in range(n_cells)])
    a = ad.AnnData(sparse.csr_matrix(x), obs=obs, var=pd.DataFrame(index=genes))
    a.layers['data'] = a.X.copy()
    return a


@pytest.mark.parametrize('layout', ['csr', 'csc'])
def test_duplicate_entries_match_dense_module_and_cycle_scores(layout):
    x = sparse.csr_matrix(([3., .5, 1., 2., 3., 4., 5.], [0, 0, 1, 2, 3, 4, 5], [0, 7]),
                          shape=(1, 6)).asformat(layout)
    original = x.data.copy()
    a, dense = ad.AnnData(x), ad.AnnData(x.toarray())
    options = dict(source='X', n_bins=2, n_ctrl=3, random_seed=1)
    for score, extra in [(add_module_score, dict(features={'score': ['0']})),
                         (score_cell_cycle, dict(s_genes=['0'], g2m_genes=['2']))]:
        expected = score(dense, **extra, **options)
        actual = score(a, **extra, **options)
        pd.testing.assert_frame_equal(actual.obs, expected.obs)
        key = score.__name__
        controls = actual.uns['sctidy']['module_score'][key]['control_features']
        for name, genes in expected.uns['sctidy']['module_score'][key]['control_features'].items():
            np.testing.assert_array_equal(controls[name], genes)
    np.testing.assert_array_equal(x.data, original)


def test_cell_cycle_outputs_phase_rule_and_non_mutation():
    a = _toy()
    before = a.obs.copy()
    out = score_cell_cycle(a, source='layer:data', s_genes=CC_GENES_2019['s_genes'][:12],
                           g2m_genes=CC_GENES_2019['g2m_genes'][:12], n_ctrl=10)
    pd.testing.assert_frame_equal(a.obs, before)
    s, g, phase = out.obs['S_Score'], out.obs['G2M_Score'], out.obs['Phase']
    assert set(phase) <= {'G1', 'S', 'G2M', 'Undecided'}
    assert ((phase == 'G1') == ((s < 0) & (g < 0))).all()
    assert (phase[(s > g) & ~((s < 0) & (g < 0))] == 'S').all()
    record = out.uns['sctidy']['module_score']['score_cell_cycle']
    assert record['n_ctrl'] == 10 and set(record['control_features']) == {'S_Score', 'G2M_Score'}


def test_seed_determinism_and_split_differs():
    a = _toy()
    kw = dict(source='layer:data', features={'M': ['G1', 'G2', 'G3', 'G4']}, n_bins=6, n_ctrl=20)
    one = add_module_score(a, random_seed=3, **kw).obs['M']
    pd.testing.assert_series_equal(one, add_module_score(a, random_seed=3, **kw).obs['M'])
    assert not np.allclose(one, add_module_score(a, random_seed=4, **kw).obs['M'])
    split = add_module_score(a, random_seed=3, split_column='sample', **kw)
    assert set(split.uns['sctidy']['module_score']['add_module_score']['control_features']) == {'a/M', 'b/M'}


def test_inplace_overwrite_and_errors():
    a = _toy()
    kw = dict(source='layer:data', features={'M': ['G1', 'G2']}, n_bins=6, n_ctrl=5)
    assert add_module_score(a, inplace=True, **kw) is a and 'M' in a.obs
    with pytest.raises(ValueError, match='overwrite'):
        add_module_score(a, **kw)
    add_module_score(a, overwrite=True, **kw)
    with pytest.raises(ValueError, match='no features present'):
        add_module_score(a, source='layer:data', features={'Z': ['nope']}, n_bins=6, n_ctrl=5)
    with pytest.raises(ValueError, match='exceeds'):
        add_module_score(a, source='layer:data', features={'Q': ['G1']}, n_bins=6, n_ctrl=500)
    with pytest.raises(ValueError, match='seed'):
        add_module_score(a, source='layer:data', features={'Q': ['G1']}, random_seed=1.5)
    with pytest.warns(UserWarning, match='absent'):
        add_module_score(a, source='layer:data', features={'W': ['G1', 'missing']},
                         n_bins=6, n_ctrl=5)


def test_dense_and_sparse_sources_agree():
    a = _toy()
    a.layers['dense'] = a.layers['data'].toarray()
    kw = dict(features={'M': ['G5', 'G6', 'G7']}, n_bins=6, n_ctrl=15, random_seed=1)
    np.testing.assert_allclose(add_module_score(a, source='layer:data', **kw).obs['M'],
                               add_module_score(a, source='layer:dense', **kw).obs['M'],
                               rtol=0, atol=1e-12)


def test_scaled_module_is_public():
    assert {'add_module_score', 'score_cell_cycle'} <= set(sc_cell_cycle.__all__)
