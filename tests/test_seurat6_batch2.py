"""Pure-Python tests for the Seurat 6.0.1 scSLIDE batch 2 ports (no R needed).

Covers the R RNG port against constants produced once by R 4.5.3
(``set.seed`` + ``sample``), validation errors, non-mutation, and structural
checks.  Numerical parity with Seurat lives in
``test_seurat6_batch2_r_oracle.py``.
"""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.stats import sample_density as ssd
from sctidy._r.kernel_pls import kernel_pls
from sctidy.stats._scslide_core import _leverage_score, _scale_rows


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def _adata(seed=0, n=240, g=40):
    rng = np.random.default_rng(seed)
    donor = np.repeat(['s_1', 's_2', 's_3', 's_4'], n // 4)
    rng.shuffle(donor)
    sev = {'s_1': 0.5, 's_2': 1.5, 's_3': 2.5, 's_4': 3.5}
    y = np.array([sev[d] for d in donor])
    x = rng.gamma(1.0, 1.0, size=(n, g))
    x[:, :5] += y[:, None] * rng.uniform(0.2, 0.6, size=5)
    x[x < 0.4] = 0
    obs = pd.DataFrame({'donor': donor, 'severity': y, 'grp': rng.choice(['a', 'b'], size=n),
                        'status': np.where(y > 2, 'case', 'ctrl')},
                       index=[f'cell{i}' for i in range(n)])
    a = ad.AnnData(X=sparse.csr_matrix(np.log1p(x)), obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(g)]))
    a.obsm['X_pca'] = rng.normal(size=(n, 12))
    a.obsm['X_other'] = rng.normal(size=(n, 6))
    return a


def _snapshot(a):
    return (a.X.copy(), a.obs.copy(), {k: v.copy() for k, v in a.obsm.items()}, dict(a.layers), dict(a.uns))


def _same(a, snap):
    x, obs, obsm, layers, uns = snap
    assert (a.X != x).nnz == 0
    pd.testing.assert_frame_equal(a.obs, obs)
    assert set(a.obsm) == set(obsm) and all(np.array_equal(a.obsm[k], obsm[k]) for k in obsm)
    assert set(a.layers) == set(layers) and dict(a.uns) == uns


# ---------------------------------------------------------------------------
# sketching
# ---------------------------------------------------------------------------
def test_sketch_semantics_and_validation():
    a = _adata()
    snap = _snapshot(a)
    out = ssd.sketch_data_by_group(a, source='X', groupby='donor', n_cells=20)
    _same(a, snap)
    assert len(out['cells']) == 80
    assert list(out['cells']) == [c for c in a.obs_names if c in set(out['cells'])]    # adata order
    assert (out['leverage_score'] == 1.0).all()
    counts = a.obs.loc[out['cells'], 'donor'].value_counts()
    assert (counts == 20).all()
    named = ssd.sketch_data_by_group(a, source='X', groupby='donor', n_cells={'s_2': 7, 's_1': 3})
    vc = a.obs.loc[named['cells'], 'donor'].value_counts().to_dict()
    first = a.obs['donor'].iloc[0]
    assert vc['s_2'] == 7 and vc['s_1'] == 3 and all(vc[d] == 7 for d in vc if d not in ('s_1', 's_2'))
    assert first in vc
    small = ssd.sketch_data_by_group(a, source='X', groupby='donor', n_cells=5, min_cells_per_group=61)
    assert len(small['cells']) == a.n_obs                      # every group below min.cells kept whole
    with pytest.raises(ValueError, match='length must match'):
        ssd.sketch_data_by_group(a, source='X', groupby='donor', n_cells=[1, 2])
    with pytest.raises(ValueError, match='every group'):
        ssd.sketch_data_by_group(a, source='X', groupby='donor', n_cells={'s_1': {'a': 2}})
    with pytest.raises(ValueError, match='method'):
        ssd.sketch_data(a, source='X', n_cells=5, method='uniform')
    with pytest.raises(ValueError, match='features'):
        ssd.sketch_data(a, source='X', n_cells=5, method='LeverageScore')
    with pytest.raises(ValueError, match='features are only used'):
        ssd.sketch_data(a, source='X', n_cells=5, method='Uniform', features=['g1'])
    with pytest.raises(ValueError, match='groupby'):
        ssd.sketch_data_by_group(a, source='X', groupby='nope', n_cells=5)
    keep = ssd.sketch_data(a, source='X', n_cells=10 ** 6, method='Uniform')
    assert list(keep['cells']) == list(a.obs_names)
    # different seed -> different cells; same seed -> deterministic
    s1 = ssd.sketch_data(a, source='X', n_cells=30, method='Uniform', random_seed=1)
    assert list(s1['cells']) == list(ssd.sketch_data(a, source='X', n_cells=30, method='Uniform', random_seed=1)['cells'])
    assert list(s1['cells']) != list(ssd.sketch_data(a, source='X', n_cells=30, method='Uniform', random_seed=2)['cells'])


def test_leverage_score_structure():
    rng = np.random.default_rng(1)
    m = rng.normal(size=(15, 300))
    lev = _leverage_score(m, None, 123)
    assert lev.shape == (300,) and np.isclose(lev.sum(), 14) and (lev >= 0).all() and (lev <= 1 + 1e-12).all()
    a = _adata()
    feats = list(a.var_names[:20])
    out = ssd.sketch_data(a, source='X', n_cells=50, method='LeverageScore', features=feats)
    assert len(out['cells']) == 50 and np.isclose(out['leverage_score'].sum(), 19)
    with pytest.raises(ValueError, match='rank-deficient'):
        big = np.zeros((10, 8000))
        big[0] = 1.0
        _leverage_score(big, None, 1)


# ---------------------------------------------------------------------------
# QuickCorTest
# ---------------------------------------------------------------------------
def test_quick_cor_test_structure_and_validation():
    a = _adata()
    snap = _snapshot(a)
    out = ssd.quick_cor_test(a, source='X', response='severity', groupby='grp', top_prop=0.1, min_cells=50)
    _same(a, snap)
    assert set(out['features_by_group']) == {'a', 'b'}
    for g, genes in out['features_by_group'].items():
        cor = out['correlations'][g]
        assert len(genes) == int(np.ceil(0.1 * cor.shape[1]))
        top = cor.iloc[0].abs().sort_values(ascending=False, kind='stable').index[:len(genes)]
        assert set(top) == set(genes)
    dense = a.copy()
    dense.X = a.X.toarray()
    np.testing.assert_allclose(
        ssd.quick_cor_test(dense, source='X', response='severity')['correlations']['all'].to_numpy(),
        ssd.quick_cor_test(a, source='X', response='severity')['correlations']['all'].to_numpy(), rtol=1e-12)
    skipped = ssd.quick_cor_test(a, source='X', response='severity', groupby='donor', min_cells=61)
    assert skipped['features'] == [] and all(v is None for v in skipped['features_by_group'].values())
    with pytest.raises(ValueError, match='one and only one'):
        ssd.quick_cor_test(a, source='X', response=['severity', 'grp'])
    with pytest.raises(ValueError, match='at least one'):
        ssd.quick_cor_test(a, source='X', response='severity', top_prop=None)
    with pytest.raises(ValueError, match='top_prop'):
        ssd.quick_cor_test(a, source='X', response='severity', top_prop=1.5)
    b = a.copy()
    b.obs.loc[b.obs_names[0], 'severity'] = np.nan
    with pytest.raises(ValueError, match='NA'):
        ssd.quick_cor_test(b, source='X', response='severity')


# ---------------------------------------------------------------------------
# RunPLS / ProjectCellEmbeddings
# ---------------------------------------------------------------------------
def _scaled(a):
    return ad.AnnData(X=_scale_rows(a.X), obs=a.obs.copy(), var=a.var.copy())


def test_kernel_pls_properties():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 8))
    y = x[:, :2] @ np.array([[1.0], [-2.0]]) + rng.normal(scale=0.1, size=(60, 1))
    fit = kernel_pls(x, y, 8)
    t = fit['scores']
    gram = t.T @ t
    np.testing.assert_allclose(gram - np.diag(np.diag(gram)), 0, atol=1e-9)      # orthogonal scores
    # full-rank PLS reproduces the least-squares fit
    beta = np.linalg.lstsq(np.column_stack([np.ones(60), x]), y, rcond=None)[0]
    np.testing.assert_allclose(fit['fitted'][:, :, -1], np.column_stack([np.ones(60), x]) @ beta, atol=1e-9)
    np.testing.assert_allclose(fit['x_var'].sum(), fit['x_total_var'], rtol=1e-10)


def test_run_pls_outputs_and_validation():
    a = _adata()
    sc = _scaled(a)
    snap = (sc.X.copy(), sc.obs.copy())
    out = ssd.run_pls(sc, source='X', response='severity', n_comps=4)
    assert np.array_equal(sc.X, snap[0]) and sc.obs.equals(snap[1])
    assert out['scores'].shape == (a.n_obs, 4) and out['projection'].shape == (a.n_vars, 4)
    assert list(out['R2'].columns) == ['(Intercept)', '1 comps', '2 comps', '3 comps', '4 comps']
    assert out['R2'].iloc[0, 0] == 0 and np.all(np.diff(out['R2'].to_numpy()[0]) >= -1e-12)
    np.testing.assert_allclose(sc.X @ out['projection'].to_numpy(), out['scores'].to_numpy(), atol=1e-9)
    cat = ssd.run_pls(sc, source='X', response='status', n_comps=3)
    assert list(cat['R2'].index) == ['statuscase', 'statusctrl']
    multi = ssd.run_pls(sc, source='X', response=['severity', 'status'], n_comps=3)
    assert list(multi['R2'].index) == ['severity', 'statuscase', 'statusctrl']
    # discriminating power on unscaled input: sklearn's default scale=True is a
    # different model; scale=False (centring only, as kernelpls) agrees up to sign
    from sklearn.cross_decomposition import PLSRegression
    raw = ad.AnnData(X=a.X.toarray(), obs=a.obs.copy(), var=a.var.copy())
    ours = ssd.run_pls(raw, source='X', response='severity', n_comps=4)['scores'].to_numpy()
    y = a.obs[['severity']].to_numpy()
    assert not np.allclose(np.abs(PLSRegression(n_components=4).fit(raw.X, y).x_scores_), np.abs(ours), rtol=1e-3)
    np.testing.assert_allclose(np.abs(PLSRegression(n_components=4, scale=False).fit(raw.X, y).x_scores_),
                               np.abs(ours), rtol=1e-6, atol=1e-8)
    for method in ('cppls', 'spls'):
        with pytest.raises(NotImplementedError, match='not ported'):
            ssd.run_pls(sc, source='X', response='severity', method=method)
    with pytest.raises(ValueError, match="'plsr'"):
        ssd.run_pls(sc, source='X', response='severity', method='pcr')
    with pytest.raises(TypeError, match='sparse'):
        ssd.run_pls(a, source='X', response='severity')
    with pytest.warns(UserWarning, match='not available'):
        ssd.run_pls(sc, source='X', response='severity', features=['g1', 'g2', 'g3', 'zzz'], n_comps=2)
    with pytest.raises(ValueError, match='features are not found'):
        ssd.run_pls(sc, source='X', response='severity', features=['zzz'])


def test_project_cell_embeddings_scaling():
    a = _adata()
    ref = a[:120]
    out = ssd.run_pls(_scaled(ref), source='X', response='severity', n_comps=3)
    proj = ssd.project_cell_embeddings(a, ref, query_source='X', reference_source='X',
                                       loadings=out['projection'])
    assert proj.shape == (a.n_obs, 3)
    # on the reference cells the projection equals the training scores (same scaling, no clipping)
    np.testing.assert_allclose(proj.iloc[:120].to_numpy(), out['scores'].to_numpy(), atol=1e-9)
    two = ssd.project_cell_embeddings(a, ref, query_source='X', reference_source='X',
                                      loadings=out['projection'], n_comps=2)
    np.testing.assert_allclose(two.to_numpy(), proj.iloc[:, :2].to_numpy())
    with pytest.raises(ValueError, match='n_comps'):
        ssd.project_cell_embeddings(a, ref, query_source='X', reference_source='X',
                                    loadings=out['projection'], n_comps=4)
    with pytest.raises(TypeError, match='loadings'):
        ssd.project_cell_embeddings(a, ref, query_source='X', reference_source='X',
                                    loadings=out['projection'].to_numpy())


def test_project_cell_embeddings_accepts_sctidy_objects():
    from sctidy.core.tidy_object import sctidy_object
    a = _adata()
    ref = a[:120]
    out = ssd.run_pls(_scaled(ref), source='X', response='severity', n_comps=3)
    native = ssd.project_cell_embeddings(a, ref, query_source='X', reference_source='X',
                                         loadings=out['projection'])
    wrapped = ssd.project_cell_embeddings(sctidy_object(a), sctidy_object(ref.copy()), query_source='X',
                                          reference_source='X', loadings=out['projection'])
    assert isinstance(wrapped, pd.DataFrame)
    pd.testing.assert_frame_equal(wrapped, native)


# ---------------------------------------------------------------------------
# FindsmNN / FindmmNN
# ---------------------------------------------------------------------------
def test_find_sm_nn_and_mm_nn():
    a = _adata()
    snap = _snapshot(a)
    lm = list(a.obs_names[::4])
    sm = ssd.find_sm_nn(a, reduction='pca', landmarks=lm, k_nn=5)
    assert sm['indices'].shape == (a.n_obs, 5)
    assert sm['indices'][::4, 0].tolist() == list(range(len(lm)))         # landmarks find themselves
    assert np.all(np.diff(sm['distances'], axis=1) >= 0)
    mm = ssd.find_mm_nn(a, reductions=['pca', 'other'], landmarks=lm, k_nn=5, knn_range=40,
                        fix_wnn_weights=[0.5, 0.5])
    _same(a, snap)
    assert mm['indices'].shape == (a.n_obs, 20)                            # k = max(20, k_nn)
    assert (mm['weights'].to_numpy() == 0.5).all()
    assert np.all(np.diff(mm['distances'], axis=1) >= -1e-15)
    calc = ssd.find_mm_nn(a, reductions=['pca', 'other'], landmarks=lm, k_nn=5, knn_range=40)
    np.testing.assert_allclose(calc['weights'].sum(axis=1), 1.0)
    np.testing.assert_allclose(calc['sigma'], mm['sigma'])
    with pytest.warns(UserWarning, match='knn.range'):
        ssd.find_mm_nn(a, reductions=['pca', 'other'], landmarks=lm, k_nn=5, knn_range=500,
                       fix_wnn_weights=[0.5, 0.5])
    with pytest.raises(ValueError, match='at least max'):
        ssd.find_mm_nn(a, reductions=['pca', 'other'], landmarks=lm, k_nn=5, knn_range=10)
    with pytest.raises(ValueError, match='fix.wnn.weights'):
        ssd.find_mm_nn(a, reductions=['pca', 'other'], landmarks=lm, fix_wnn_weights=[1.0])
    with pytest.raises(ValueError, match='larger than 1'):
        ssd.find_sm_nn(a, reduction='pca', landmarks=lm, k_nn=2)
    with pytest.raises(ValueError, match='landmarks not found'):
        ssd.find_sm_nn(a, reduction='pca', landmarks=['nope'])
    with pytest.raises(KeyError, match='unknown reduction'):
        ssd.find_sm_nn(a, reduction='missing', landmarks=lm)


# ---------------------------------------------------------------------------
# GenerateSampleObject / PrepareSampleObject
# ---------------------------------------------------------------------------
def test_generate_sample_object_method():
    from sctidy.core.tidy_object import sctidy_object

    a = _adata(n=40, g=10)
    nn = ssd.find_sm_nn(a, reduction='pca', landmarks=list(a.obs_names[::4]), k_nn=6)
    obj = sctidy_object(a)
    before = obj.adata.copy()
    options = dict(neighbors=nn, groupby='donor', k_nn=4, normalization_method='LogNormalize')
    expected = ssd.generate_sample_object(obj, **options)
    actual = obj.generate_sample_object(**options)
    assert isinstance(actual, sctidy_object) and isinstance(expected, sctidy_object)
    got, want = actual.adata, expected.adata
    np.testing.assert_array_equal(got.X, want.X)
    np.testing.assert_array_equal(got.layers['counts'], want.layers['counts'])
    pd.testing.assert_frame_equal(got.obs, want.obs)
    pd.testing.assert_frame_equal(got.var, want.var)
    assert got.uns['sample_object'] == want.uns['sample_object']
    with pytest.raises(ValueError, match='exceeds'):
        obj.generate_sample_object(**dict(options, k_nn=7))
    _same(obj.adata, _snapshot(before))
    pd.testing.assert_frame_equal(obj.adata.var, before.var)


def test_generate_sample_object_counts_and_labels():
    a = _adata()
    a.obs['ctype'] = np.where(np.arange(a.n_obs) % 2 == 0, 'T cell', 'B cell')
    snap = _snapshot(a)
    lm = list(a.obs_names[::6])
    nn = ssd.find_sm_nn(a, reduction='pca', landmarks=lm, k_nn=6)
    g = ssd.generate_sample_object(a, neighbors=nn, groupby='donor', k_nn=4, rename_column='ctype')
    _same(a, snap)
    assert list(g.obs_names) == ['s-1', 's-2', 's-3', 's-4']
    assert g.var_names[0] == 'T_cell_LM1' and list(g.var['landmark']) == lm
    is_lm = a.obs_names.isin(lm)
    # every non-landmark cell contributes exactly k_nn counts
    assert g.layers['counts'].sum() == 4 * (~is_lm).sum()
    per = a.obs.loc[~is_lm, 'donor'].value_counts().sort_index().to_numpy() * 4
    np.testing.assert_array_equal(g.layers['counts'].sum(axis=1), per)
    np.testing.assert_allclose(g.X, ssd.normalize_chi_squared(g.layers['counts'].T).T)
    assert list(g.obs.columns) == ['donor', 'severity', 'status']
    # discriminating power: counting landmark cells too changes the counts
    wrong = np.zeros_like(g.layers['counts'])
    lev = {d: i for i, d in enumerate(['s_1', 's_2', 's_3', 's_4'])}
    for c in range(a.n_obs):
        np.add.at(wrong[lev[a.obs['donor'].iloc[c]]], nn['indices'][c, :4], 1)
    assert not np.array_equal(wrong, g.layers['counts'])
    # cells.use, zero-filled samples, LogNormalize
    use = list(a.obs_names[a.obs['donor'].isin(['s_1', 's_2'])])
    g2 = ssd.generate_sample_object(a, neighbors=nn, groupby='donor', cells=use, normalization_method='LogNormalize',
                                    add_metadata=False)
    assert g2.layers['counts'][2:].sum() == 0 and (g2.X[2:] == 0).all()
    assert g2.obs.shape[1] == 0
    with pytest.raises(ValueError, match='exceeds'):
        ssd.generate_sample_object(a, neighbors=nn, groupby='donor', k_nn=7)
    with pytest.raises(ValueError, match='normalization'):
        ssd.generate_sample_object(a, neighbors=nn, groupby='donor', normalization_method='CLR')
    # R checks the number of samples on all neighbour cells, before cells.use
    g3 = ssd.generate_sample_object(a, neighbors=nn, groupby='status', cells=use)
    assert list(g3.obs_names) == ['case', 'ctrl'] and g3.layers['counts'][0].sum() == 0
    b = a.copy()
    b.obs['one'] = 'x'
    with pytest.raises(ValueError, match='fewer than two'):
        ssd.generate_sample_object(b, neighbors=nn, groupby='one')
    with pytest.raises(TypeError, match='neighbors'):
        ssd.generate_sample_object(a, neighbors=nn['indices'], groupby='donor')


def test_prepare_sample_object_end_to_end_structure():
    a = _adata()
    snap = _snapshot(a)
    hvg = list(a.var_names[:30])
    out = ssd.prepare_sample_object(a, source='X', response='severity', variable_features=hvg,
                                    groupby_sketch='donor', n_cells_per_group=40, n_cells_landmark=50,
                                    n_comps=4, n_dims=10, knn_range=40,
                                    groupby_cor_test=None)
    _same(a, snap)
    assert len(out['training_cells']) == 160 and len(out['landmarks']) == 50
    assert set(out['landmarks']) <= set(out['training_cells'])
    assert out['embedding'].shape == (a.n_obs, 4) and list(out['embedding'].columns)[0] == 'proj_pls_1'
    assert out['neighbors']['indices'].shape == (a.n_obs, 20)
    g = ssd.generate_sample_object(a, neighbors=out['neighbors'], groupby='donor')
    assert g.shape == (4, 50)
    single = ssd.prepare_sample_object(a, source='X', response='severity', variable_features=hvg,
                                       modality='single', groupby_sketch='donor', n_cells_per_group=40,
                                       n_cells_landmark=50, n_comps=4, add_hvg=False,
                                       landmark_cells=out['landmarks'], training_cells=out['training_cells'])
    assert list(single['landmarks']) == list(out['landmarks'])
    assert single['neighbors']['indices'].shape == (a.n_obs, 5)
    with pytest.raises(ValueError, match='modality'):
        ssd.prepare_sample_object(a, source='X', response='severity', variable_features=hvg, modality='both')
    with pytest.raises(ValueError, match='subset of the training'):
        ssd.prepare_sample_object(a, source='X', response='severity', variable_features=hvg,
                                  training_cells=list(a.obs_names[:100]), landmark_cells=list(a.obs_names[150:200]),
                                  add_hvg=False)
    with pytest.raises(ValueError, match='variable_features'):
        ssd.prepare_sample_object(a, source='X', response='severity', variable_features=[])


def test_quick_cor_test_ignores_stored_zeros_in_min_pct():
    # Detection counts cells with a value > 0, so stored zeros give the dense result.
    rng = np.random.default_rng(6)
    dense = np.log1p(rng.poisson(0.3, (400, 50)).astype(float))   # ~26% detection, near min_pct
    obs = pd.DataFrame({'cond': rng.choice(['a', 'b'], 400)}, index=[f'c{i}' for i in range(400)])
    var = pd.DataFrame(index=[f'g{i}' for i in range(50)])
    rows, cols = np.nonzero(np.ones_like(dense, dtype=bool))      # store every zero explicitly
    stored = sparse.csr_matrix((dense[rows, cols], (rows, cols)), shape=dense.shape)
    assert (stored.data == 0).any()
    kw = dict(source='X', response='cond', min_pct=0.25, top_prop=0.2, min_cells=10)
    on_dense = ssd.quick_cor_test(ad.AnnData(dense, obs=obs, var=var), **kw)
    on_stored = ssd.quick_cor_test(ad.AnnData(stored, obs=obs, var=var), **kw)
    assert on_dense['correlations']['all'].shape[1] < 50                # min_pct removes genes
    assert list(on_stored['correlations']['all']) == list(on_dense['correlations']['all'])
    assert list(on_stored['features']) == list(on_dense['features'])
