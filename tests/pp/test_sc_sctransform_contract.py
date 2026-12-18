"""Contract tests for ``run_sctransform`` (no R): API, copy/inplace/overwrite,
h5ad round trip, the ``max_dense_bytes`` bound and bitwise chunk-size invariance."""
import math

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from sctidy import sctidy_object
from sctidy.pp import sctransform as sct
from sctidy._r.random import _RUnif, _sample_prob, _sample_prob_certified
from sctidy.pp.sctransform import run_sctransform

FAST = dict(n_genes=5, n_top_genes=6)


def fixture():
    rng = np.random.default_rng(2611)
    n, p = 40, 18
    depth = rng.lognormal(0., .4, size=n)
    mean = np.exp(rng.normal(.3, 1., size=p))
    size = np.exp(rng.normal(.4, .6, size=p))
    x = rng.negative_binomial(size, size/(size+np.outer(depth, mean)))
    x[:, -1] = 0
    x[:2, -1] = 1                                   # below min_cells: unmodeled
    x[x.sum(axis=1) == 0, 0] = 1
    a = ad.AnnData(sparse.csr_matrix(x.astype(float)))
    a.obs_names = [f'c{i}' for i in range(n)]
    a.var_names = [f'g{j}' for j in range(p)]
    a.layers['counts'] = a.X.copy()
    a.obs['lib'] = 'L1'
    return a


@pytest.fixture(scope='module')
def fitted():
    a = fixture()
    return a, run_sctransform(a, source='X', **FAST)


def _same(x, y):
    if sparse.issparse(x):
        x, y = sparse.csr_matrix(x), sparse.csr_matrix(y)
        return (x.shape == y.shape and np.array_equal(x.indptr, y.indptr)
                and np.array_equal(x.indices, y.indices) and np.array_equal(x.data, y.data))
    return np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)


def _assert_identical(o1, o2, key='sct'):
    for layer in (f'{key}_counts', f'{key}_data'):
        assert _same(o1.layers[layer], o2.layers[layer])
    assert _same(o1.obsm[f'{key}_scale_data'], o2.obsm[f'{key}_scale_data'])
    cols = [c for c in o1.var if c.startswith(f'{key}_')]
    for c in cols:
        assert _same(o1.var[c].to_numpy(), o2.var[c].to_numpy()), c
    r1 = dict(o1.uns['sctidy']['sctransform'][key]); r2 = dict(o2.uns['sctidy']['sctransform'][key])
    for field in ('execution', 'source', 'library_column'):
        r1.pop(field); r2.pop(field)
    assert _norm(r1) == _norm(r2)


def _norm(value):
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_norm(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def test_copy_outputs_and_nonmutation(fitted):
    a, out = fitted
    before = fixture()
    assert out is not a
    assert _same(a.X, before.X) and list(a.layers) == ['counts'] and list(a.var.columns) == []
    assert 'sctidy' not in a.uns
    n, p = a.shape
    rec = out.uns['sctidy']['sctransform']['sct']
    assert sparse.issparse(out.layers['sct_counts']) and out.layers['sct_counts'].shape == (n, p)
    assert sparse.issparse(out.layers['sct_data'])
    k = len(rec['scale_data_features'])
    assert out.obsm['sct_scale_data'].shape == (n, k) and k == len(rec['variable_features']) == 6
    # Gene order of scale.data = intersect(rownames, VariableFeatures).
    assert rec['scale_data_features'] == [g for g in out.var_names if g in set(rec['variable_features'])]
    assert not out.var.loc['g17', 'sct_modeled']
    assert np.isnan(out.var.loc['g17', 'sct_residual_variance'])
    assert out.layers['sct_counts'][:, -1].nnz == 0
    expect = np.vectorize(math.log1p)(out.layers['sct_counts'].toarray())   # glibc log1p, as R
    np.testing.assert_allclose(out.layers['sct_data'].toarray(), expect, rtol=0, atol=0)
    # Seurat clips to +-sqrt(n/30) and then centers, so |value| <= 2 * clip.
    assert np.all(np.abs(out.obsm['sct_scale_data']) <= 2*math.sqrt(n/30)+1e-12)
    np.testing.assert_allclose(out.obsm['sct_scale_data'].mean(axis=0), 0, atol=1e-12)
    assert rec['parameters']['ncells'] == 5000 and rec['parameters']['n_cells'] == n
    assert rec['parameters']['seed_use'] == 1448145
    assert rec['seurat_version'] == '6.0.1' and rec['sctransform_version'] == '0.4.3'
    assert rec['glmgampoi_reference_version'] == '1.26.0'
    ranks = out.var.loc[rec['variable_features'], 'sct_variable_rank'].tolist()
    assert ranks == list(range(1, 7))
    rv = out.var.loc[rec['variable_features'], 'sct_residual_variance'].to_numpy()
    assert np.all(np.diff(rv) <= 0)


def test_h5ad_round_trip(fitted, tmp_path):
    _, out = fitted
    path = tmp_path/'sct.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    _assert_identical(out, back)


def test_chunk_size_is_bitwise_invariant(fitted):
    a, out = fitted
    for chunk in (1, 4):
        other = run_sctransform(a, source='X', chunk_size=chunk, **FAST)
        assert other.uns['sctidy']['sctransform']['sct']['execution']['chunk_size'] == chunk
        _assert_identical(out, other)


def test_max_dense_bytes_bound(fitted):
    a, out = fitted
    n = a.n_obs
    k = len(out.uns['sctidy']['sctransform']['sct']['variable_features'])
    need = 8*n*k+8*sct._CHUNK_ARRAYS*n                # scale.data + one-gene chunk
    with pytest.raises(ValueError, match='max_dense_bytes exceeded'):
        run_sctransform(a, source='X', max_dense_bytes=need-1, **FAST)
    with pytest.raises(ValueError, match='max_dense_bytes exceeded'):
        run_sctransform(a, source='X', max_dense_bytes=need, chunk_size=2, **FAST)
    tight = run_sctransform(a, source='X', max_dense_bytes=need, **FAST)
    assert tight.uns['sctidy']['sctransform']['sct']['execution']['chunk_size'] == 1
    _assert_identical(out, tight)


def test_inplace_overwrite_key_and_wrapper(fitted):
    a = fixture()
    _, ref = fitted
    result = run_sctransform(a, source='layer:counts', inplace=True, **FAST)
    assert result is a and 'sct_counts' in a.layers
    _assert_identical(ref, a)
    with pytest.raises(ValueError, match='already exist'):
        run_sctransform(a, source='X', inplace=True, **FAST)
    run_sctransform(a, source='X', inplace=True, overwrite=True, **FAST)
    other = run_sctransform(a, source='X', key_added='sct2', **FAST)
    assert set(other.uns['sctidy']['sctransform']) == {'sct', 'sct2'}
    assert 'sct2' not in a.uns['sctidy']['sctransform']
    wrapped = sctidy_object(fixture()).run_sctransform(source='X', library_column='lib', **FAST)
    assert isinstance(wrapped, sctidy_object)
    _assert_identical(ref, wrapped.adata)


@pytest.mark.parametrize('kwargs, match', [
    (dict(do_scale=True), 'do_scale'),
    (dict(do_center=False), 'do_center'),
    (dict(vars_to_regress=['lib']), 'vars_to_regress'),
    (dict(conserve_memory=True), 'conserve_memory'),
    (dict(residual_features=['g1']), 'residual_features'),
    (dict(do_correct_umi=False, return_only_var_genes=False), 'unmodeled'),
    (dict(n_cells=0), 'n_cells'),
    (dict(random_seed=2**31), 'random_seed'),
    (dict(n_top_genes=True), 'n_top_genes'),
    (dict(max_dense_bytes=0), 'max_dense_bytes'),
    (dict(chunk_size=0), 'chunk_size'),
    (dict(key_added='a b'), 'key_added'),
    (dict(clip_range=(1,)), 'clip_range'),
    (dict(library_column='missing'), 'library_column'),
])
def test_rejections(kwargs, match):
    with pytest.raises(ValueError, match=match):
        run_sctransform(fixture(), source='X', **{**FAST, **kwargs})


def test_multiple_libraries_and_zero_total_rejected():
    a = fixture(); a.obs['lib'] = ['L1']*20+['L2']*20
    with pytest.raises(ValueError, match='multiple libraries'):
        run_sctransform(a, source='X', library_column='lib', **FAST)
    a = fixture(); x = a.X.toarray(); x[3] = 0; a.X = sparse.csr_matrix(x)
    with pytest.raises(ValueError, match='zero-total'):
        run_sctransform(a, source='X', **FAST)


def test_certified_sampler_matches_r_sampler():
    rng = np.random.default_rng(5)
    for trial in range(20):
        prob = rng.gamma(.7, size=int(rng.integers(5, 60)))
        size = int(rng.integers(1, len(prob)+1)) if trial else 1
        expect = _sample_prob(_RUnif(trial), prob.copy(), size)
        got, cert = _sample_prob_certified(_RUnif(trial), prob.copy(), size)
        assert np.array_equal(got, expect)
        assert cert['draws'] == size and cert['certified'] == (cert['min_margin'] > cert['delta']
                                                               and cert['near_tie_draws'] == 0)
