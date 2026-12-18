import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.trajectory.monocle2_reduction import (
    variance_stabilize_monocle2_expression as vst,
    prepare_monocle2_expression as prep,
    reduce_monocle2_dimension as reduce,
)


def fixture(n=90):
    rng = np.random.default_rng(23)
    cells = [f'c{i}' for i in range(n)]
    counts = pd.DataFrame(rng.poisson(5, (12, n)), index=[f'g{i}' for i in range(12)], columns=cells)
    meta = pd.DataFrame({'batch': np.tile(['a', 'b', 'c'], n//3), 'z': np.linspace(-1, 1, n)}, index=cells)
    sf = pd.Series(np.linspace(.7, 1.4, n), index=cells)
    return counts, meta, sf


def test_vst_exact_and_expr_matrix():
    c, m, sf = fixture()
    before = c.copy(deep=True)
    q = c.to_numpy()/sf.to_numpy()
    expected = np.log2((1.8+.4*q+2*np.sqrt(.2*q*(1.8+.2*q)))/.8)
    actual = vst(c, asympt_disp=.2, extra_pois=.8, size_factors=sf, round_vals=False)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    direct = vst(c/sf, asympt_disp=.2, extra_pois=.8, expression_matrix=True)
    np.testing.assert_allclose(direct, actual)
    pd.testing.assert_frame_equal(c, before)
    rounded = vst(c, asympt_disp=.2, extra_pois=.8, size_factors=sf)
    assert not np.allclose(rounded, actual)


@pytest.mark.parametrize('method', ['log', 'none', 'VST'])
def test_sparse_dense_alignment_and_immutability(method):
    c, m, sf = fixture()
    kw = dict(normalization_method=method, asympt_disp=.2, extra_pois=.8, size_factors=sf,
              genes=['g7', 'g1', 'g4'], residual_formula='~C(batch)+z')
    a = prep(c, m.iloc[::-1], **kw)
    s = sparse.coo_matrix(c.to_numpy())
    b = prep(s, m, gene_ids=c.index, cell_ids=c.columns, **kw)
    pd.testing.assert_frame_equal(a['expression'], b['expression'])
    assert a['expression'].index.tolist() == ['g1', 'g4', 'g7']
    pd.testing.assert_frame_equal(a['metadata'], m)
    np.testing.assert_allclose(a['expression'].std(axis=1), 1)


def test_intercept_preserved_and_nointercept():
    c, m, sf = fixture()
    base = prep(c, m, size_factors=sf, scaling=False)
    for formula in ['~z', '~0+z', '~C(batch)+z', '~0+C(batch)+z']:
        a = prep(c, m, size_factors=sf, residual_formula=formula, scaling=False)
        d = a['design']
        beta = np.linalg.lstsq(d, base['expression'].T, rcond=None)[0]
        keep = d.columns != 'Intercept'
        expected = base['expression'] - (d.iloc[:, keep].to_numpy() @ beta[keep]).T
        np.testing.assert_allclose(a['expression'], expected)
    a = prep(c, m, size_factors=sf, residual_formula='~z', scaling=False)
    np.testing.assert_allclose(a['expression'].mean(axis=1), base['expression'].mean(axis=1))
    m['same'] = m.z
    with pytest.raises(ValueError, match='rank deficient'):
        prep(c, m, size_factors=sf, residual_formula='~z+same')
    m.loc['c0', 'z'] = np.nan
    with pytest.raises(Exception):
        prep(c, m, size_factors=sf, residual_formula='~z')


@pytest.mark.parametrize('dtype', [bool, complex, object])
def test_dtype_validation(dtype):
    c, m, sf = fixture()
    with pytest.raises(ValueError):
        prep(c.astype(dtype), m, size_factors=sf)
    if dtype != object:
        with pytest.raises(ValueError):
            prep(sparse.csr_matrix(c.to_numpy().astype(dtype)), m, size_factors=sf,
                 gene_ids=c.index, cell_ids=c.columns)


def test_invalid_and_filtering():
    c, m, sf = fixture()
    c.loc['zero'] = 0
    a = prep(c, m, size_factors=sf)
    assert a['dropped_genes'].loc['zero', 'reason'] == 'initial_zero_variance'
    with pytest.raises(MemoryError):
        prep(c, m, size_factors=sf, max_memory_bytes=10)
    with pytest.raises(ValueError):
        prep(c, m.iloc[1:], size_factors=sf)
    with pytest.raises(ValueError):
        prep(c, m, size_factors=sf*0)
    with pytest.raises(ValueError):
        vst(c, asympt_disp=0, extra_pois=1, size_factors=sf)
    c.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        prep(c, m, size_factors=sf)


@pytest.mark.parametrize('algorithm', ['parallel', 'deflation'])
@pytest.mark.parametrize('fun', ['logcosh', 'exp'])
def test_ica_whitening_shapes_reconstruction(algorithm, fun):
    c, m, sf = fixture()
    p = prep(c, m, size_factors=sf)
    a = reduce(p, n_components=3, algorithm=algorithm, fun=fun, max_iter=1000)
    white = ((p['expression'].T-a['center'])/a['gene_scale']) @ a['K']
    np.testing.assert_allclose(white.T @ white/len(m), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(a['W'] @ a['W'].T, np.eye(3), atol=1e-12)
    expected = white.to_numpy() @ np.linalg.pinv(a['K'].to_numpy())
    np.testing.assert_allclose(a['helper_scores'].to_numpy() @ a['reconstruction_mixing'].to_numpy().T,
                               expected, atol=1e-12)
    np.testing.assert_allclose(a['A'], a['K'].to_numpy() @ np.linalg.inv(a['W']))
    np.testing.assert_allclose(a['S'], a['W'].to_numpy() @ a['K'].to_numpy().T @ p['expression'])
    b = reduce(p, n_components=3, algorithm=algorithm, fun=fun, max_iter=1000)
    np.testing.assert_array_equal(a['embedding'], b['embedding'])
    assert a['principal_graph'] is None


def test_nonconvergence_and_unsupported():
    c, m, sf = fixture()
    p = prep(c, m, size_factors=sf)
    a = reduce(p, max_iter=1)
    assert not a['diagnostics']['converged']
    for method in ['DDRTree', 'SimplePPT', 'L1-graph', 'SGL-tree']:
        with pytest.raises(ValueError):
            reduce(p, method=method)
    with pytest.raises(ValueError):
        reduce(p, method='tSNE', perplexity=30, max_iter=300)
    with pytest.raises(MemoryError):
        reduce(p, max_memory_bytes=1)


@pytest.mark.parametrize('as_sparse', [False, True])
def test_legacy_entry_vst_residual(as_sparse):
    from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory
    c, m, sf = fixture()
    x = sparse.csr_matrix(c.to_numpy()) if as_sparse else c
    ids = dict(gene_ids=c.index, cell_ids=c.columns) if as_sparse else {}
    result = fit_monocle2_trajectory(x, m, ordering_genes=c.index,
        min_cells=1, remove_outliers=False, n_principal_points=6, max_iter=2,
        normalization_method='VST', residual_formula='~C(batch)', asympt_disp=.2, extra_pois=.8, **ids)
    assert len(result['cells']) == len(m)
    assert np.isfinite(result['cells'].Pseudotime).all()
    transformed = result['preprocessing']['reduction_preparation']
    assert transformed['parameters']['normalization_method'] == 'VST'
    assert transformed['design'] is not None
    assert result['ddrtree']['Z'].shape == (2, len(m))


@pytest.mark.parametrize('formula', ['~x', '~0+x'])
def test_exact_residual_numerically_constant(formula):
    m = pd.DataFrame({'x': np.arange(8.)}, index=[f'c{i}' for i in range(8)])
    offsets = (3, 7) if formula == '~x' else (0, 0)
    c = pd.DataFrame([offsets[0]+2*m.x, offsets[1]+3*m.x], index=['linear1', 'linear2'], columns=m.index)
    cb, mb = c.copy(deep=True), m.copy(deep=True)
    sf = pd.Series(1., index=m.index)
    with pytest.raises(ValueError, match='zero_residual_variance.*numerically_constant'):
        prep(c, m, size_factors=sf, normalization_method='none', pseudocount=0,
             residual_formula=formula, scaling=True)
    if formula == '~x':
        a = prep(c, m, size_factors=sf, normalization_method='none', pseudocount=0,
                 residual_formula=formula, scaling=False)
        np.testing.assert_allclose(a['expression'], np.repeat([[3.], [7.]], 8, axis=1), atol=1e-13)
    # Independent real variation survives even when its absolute units are tiny.
    c.loc['independent'] = 1e-12*np.array([2., 4., 1., 3., 3., 1., 4., 2.])
    a = prep(c, m, size_factors=sf, normalization_method='none', pseudocount=0,
             residual_formula=formula, scaling=True)
    assert a['expression'].index.tolist() == ['independent']
    assert set(a['dropped_genes'].reason) == {'zero_residual_variance'}
    np.testing.assert_allclose(a['expression'].std(axis=1), 1.)
    pd.testing.assert_frame_equal(c.loc[cb.index], cb)
    pd.testing.assert_frame_equal(m, mb)


def test_nointercept_exact_fit_and_mixed_signal():
    m = pd.DataFrame({'x': np.arange(8.)}, index=[f'c{i}' for i in range(8)])
    c = pd.DataFrame([2*m.x.to_numpy(), 1+np.array([2.,4.,1.,3.,3.,1.,4.,2.])], index=['linear', 'signal'], columns=m.index)
    a = prep(c, m, size_factors=pd.Series(1., index=m.index), normalization_method='none', pseudocount=0,
             residual_formula='~0+x')
    assert a['expression'].index.tolist() == ['signal']
    assert a['dropped_genes'].loc['linear', 'reason'] == 'zero_residual_variance'


def test_pca_tsne():
    c, m, sf = fixture()
    p = prep(c, m, size_factors=sf)
    a = reduce(p, method='PCA', n_components=3)
    assert a['embedding'].shape == (90, 3)
    assert a['diagnostics']['auxiliary_only']
    a = reduce(p, method='tSNE', n_dims=50, perplexity=10, max_iter=300)
    b = reduce(p, method='tSNE', n_dims=50, perplexity=10, max_iter=300)
    np.testing.assert_array_equal(a['embedding'], b['embedding'])
    assert a['diagnostics']['pca_components'] == 11
    assert a['principal_graph'] is None
