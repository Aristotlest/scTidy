"""Synthetic cluster-sandwich oracles; no scientific input files."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import f, t
from anndata import AnnData
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster
from statsmodels.stats.multitest import multipletests
from sctidy.trajectory.sample_statistics import trajectory_sample_statistics as analyze


def fixture(donors=16, points=18):
    rng = np.random.default_rng(411)
    rows = []
    for d in range(donors):
        for branch in ['A', 'B']:
            for j, pt in enumerate(np.linspace(0, 1, points)):
                rows.append((f'd{d}', f's{d}_{j%2}', branch, pt, rng.normal()+2*pt, 'x' if j%2 else 'y'))
    m = pd.DataFrame(rows, columns=['donor', 'sample', 'branch', 'pt', 'z', 'batch'],
                     index=[f'barcode{i}' for i in range(len(rows))])
    offsets = rng.normal(0, .3, (donors, 4))
    noise = rng.normal(0, .25, (len(m), 4))+offsets[np.repeat(np.arange(donors), points*2)]
    y = pd.DataFrame(noise, index=m.index, columns=['trend', 'null', 'interaction', 'confounded'])
    y['trend'] += 5*m.pt
    y['interaction'] += 6*m.pt*(m.branch == 'B')
    y['confounded'] += 8*m.z
    return y, m


def run(y, m, **kw):
    args = dict(source='table', response_scale='continuous_score', pseudotime_column='pt',
        donor_column='donor', sample_column='sample', numeric_covariates=['z'],
        categorical_covariates=['batch'], spline_df=3)
    args.update(kw)
    return analyze(y, m, **args)


def test_independent_sandwich_joint_and_t_oracle():
    y, m = fixture()
    out = run(y, m, branch_column='branch', branches=['A', 'B'])
    X = out['design'].to_numpy(); response = y.trend.to_numpy()
    beta = np.linalg.solve(X.T@X, X.T@response)
    residual = response-X@beta
    scores = np.array([X[m.donor.eq(d)].T@residual[m.donor.eq(d)] for d in pd.unique(m.donor)])
    bread = np.linalg.inv(X.T@X)
    G, N, P = m.donor.nunique(), *X.shape
    covariance = G/(G-1)*(N-1)/(N-P)*bread@scores.T@scores@bread
    np.testing.assert_allclose(out['covariance']['trend'], covariance, rtol=1e-9, atol=1e-13)
    fit = sm.OLS(response, X).fit()
    np.testing.assert_allclose(covariance, cov_cluster(fit, m.donor, use_correction=True), rtol=1e-9, atol=1e-13)
    robust = fit.get_robustcov_results(cov_type='cluster', groups=m.donor, use_correction=True, df_correction=True, use_t=True)
    np.testing.assert_allclose(covariance, robust.cov_params(), rtol=1e-9, atol=1e-13)
    assert robust.df_resid_inference == G-1
    for term, frame in out['contrasts'].items():
        R = frame.to_numpy(); b = R@beta; V = R@covariance@R.T
        oracle = b@np.linalg.solve(V, b)/len(R)
        row = out['statistics'].query('feature_id == "trend" and term == @term').iloc[0]
        assert row.status == 'OK' and row.df_denom == G-1
        np.testing.assert_allclose(row.f_statistic, oracle, rtol=1e-9)
        np.testing.assert_allclose(row.p_value, f.sf(oracle, len(R), G-1), rtol=1e-9)
        np.testing.assert_allclose(float(robust.f_test(R).fvalue), oracle, rtol=1e-9)
    c = out['coefficients'].query('feature_id == "trend"').iloc[1]
    np.testing.assert_allclose(c.p_value, 2*t.sf(abs(beta[1])/np.sqrt(covariance[1, 1]), G-1))
    np.testing.assert_allclose(c.ci_high, beta[1]+t.ppf(.975, G-1)*np.sqrt(covariance[1, 1]))


def test_known_effects_covariates_sign_and_bh():
    y, m = fixture()
    out = run(y, m, branch_column='branch', branches=['A', 'B'])
    table = out['statistics'].set_index(['feature_id', 'term'])
    assert table.loc[('trend', 'trend'), 'p_value'] < 1e-7
    assert table.loc[('null', 'trend'), 'p_value'] > .01
    assert table.loc[('interaction', 'branch_interaction'), 'p_value'] < 1e-8
    assert table.loc[('interaction', 'branch_trend:B'), 'p_value'] < 1e-8
    assert table.loc[('confounded', 'trend'), 'p_value'] > .01
    unadjusted = run(y, m, numeric_covariates=[])
    assert unadjusted['statistics'].query('feature_id == "confounded"').p_value.iloc[0] < .001
    # A linear component is in the natural spline span; compare fitted endpoints,
    # not the sign of an arbitrary spline coordinate.
    coef = out['coefficients'].query('feature_id == "trend"').estimate.to_numpy()
    X = out['design'].to_numpy()
    assert (X[17]-X[0])@coef > 4
    rev = run(-y, m, branch_column='branch', branches=['A', 'B'])
    np.testing.assert_allclose(rev['coefficients'].estimate, -out['coefficients'].estimate)
    np.testing.assert_allclose(rev['statistics'].p_value, out['statistics'].p_value)
    for _, block in out['statistics'].groupby('term'):
        ok = block.status == 'OK'
        np.testing.assert_allclose(block.loc[ok, 'fdr'], multipletests(block.loc[ok, 'p_value'], method='fdr_bh')[1])


def test_alignment_sparse_raw_zero_nonmutation_and_memory():
    y, m = fixture()
    before = y.copy(); meta_before = m.copy()
    a = run(y, m); b = run(y, m.sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(a['statistics'], b['statistics'])
    raw = AnnData(sparse.csr_matrix(y), obs=m.copy(), var=pd.DataFrame(index=y.columns))
    small = raw[:, ['null']].copy(); small.raw = raw
    c = run(small, None, source='raw', features=['trend'])
    np.testing.assert_allclose(c['coefficients'].estimate, a['coefficients'].query('feature_id == "trend"').estimate)
    layer = raw.copy(); layer.layers['scores'] = layer.X.copy()
    d = run(layer, None, source='layer:scores')
    pd.testing.assert_frame_equal(d['statistics'], a['statistics'])
    y['zero'] = 0.
    z = run(y, m)['statistics'].query('feature_id == "zero"')
    assert z.reason.eq('constant_response').all() and z.p_value.isna().all()
    pd.testing.assert_frame_equal(y.drop(columns='zero'), before)
    pd.testing.assert_frame_equal(m, meta_before)
    with pytest.raises(MemoryError): run(y, m, max_dense_bytes=10)
    with pytest.raises(ValueError, match='match'): run(y, m.iloc[1:])
    with pytest.raises(ValueError, match='continuous'): run(y, m, response_scale='counts')
    with pytest.raises(ValueError): run(y, m, numeric_covariates=['__import__("os")'])


def test_na_rechecks_support_and_frozen_basis():
    y, m = fixture()
    out = run(y, m)
    y.loc[m.donor.isin([f'd{i}' for i in range(12)]), 'trend'] = np.nan
    y.loc[m.index[0], 'null'] = np.inf
    local = run(y, m)
    assert local['statistics'].query('feature_id == "trend"').reason.eq('insufficient_donors').all()
    assert local['statistics'].query('feature_id == "null"').reason.eq('nonfinite_response').all()
    np.testing.assert_array_equal(local['parameters']['spline']['knots'], out['parameters']['spline']['knots'])
    assert local['statistics'].query('feature_id == "trend"').n_donors.eq(4).all()
    # All feature-local rows missing must be represented, not crash or fill zero.
    y['missing'] = np.nan
    all_na = run(y, m)['statistics'].query('feature_id == "missing"')
    assert all_na.n_cells.eq(0).all() and all_na.p_value.isna().all()


def test_support_absent_branch_singular_and_deterministic():
    y, m = fixture()
    with pytest.raises(ValueError, match='absent'): run(y, m, branch_column='branch', branches=['A', 'missing'])
    m['alias'] = m.z
    rank = run(y, m, numeric_covariates=['z', 'alias'])
    assert rank['statistics'].reason.eq('rank_deficient_design').all()
    y['exact'] = m.pt
    assert run(y, m)['statistics'].query('feature_id == "exact"').reason.eq('deterministic_response').all()
    y.loc[(m.branch == 'B') & ~m.donor.isin(['d0', 'd1']), 'trend'] = np.nan
    out = run(y, m, branch_column='branch', branches=['A', 'B'])
    assert out['statistics'].query('feature_id == "trend"').reason.eq('insufficient_donor_pseudotime_support').all()
    # Branches with no common PT support must not produce an interaction p.
    separate = m.copy()
    separate.loc[separate.branch == 'B', 'pt'] += 2
    no_overlap = run(y[['null']], separate, branch_column='branch', branches=['A', 'B'])
    assert no_overlap['statistics'].reason.eq('insufficient_shared_branch_pseudotime_support').all()
    # Donors with only one PT each cannot supply replicated within-donor trends.
    no_within = m.copy()
    no_within['pt'] = np.repeat(np.linspace(0, 1, 16), 36)
    unsupported = run(y[['null']], no_within)
    assert unsupported['statistics'].p_value.isna().all()
    assert unsupported['statistics'].reason.eq('insufficient_donor_pseudotime_support').all()
    few_y, few_m = fixture(3)
    assert run(few_y, few_m)['statistics'].p_value.isna().all()
    rank_limited = run(few_y, few_m, min_donors=3)
    assert rank_limited['statistics'].reason.eq('singular_or_insufficient_cluster_test').all()
    assert rank_limited['statistics'].covariance_rank.le(2).all()
    # Same donor pattern can leave a rank-one score sandwich although G is large.
    m2 = m.copy(); y2 = y[['null']].copy()
    y2['null'] = np.tile(np.sin(np.linspace(0, 2, 36)), 16)
    m2.z = np.tile(np.linspace(0, 1, 36)**2, 16)
    bad = run(y2, m2)
    assert bad['statistics'].p_value.isna().all()


def test_single_donor_exploratory_and_duplicate_technical_cells():
    y, m = fixture()
    one = m.donor == 'd0'
    out = run(y.loc[one], m.loc[one], exploratory=True)
    assert np.isfinite(out['coefficients'].estimate).all()
    assert out['statistics'].status.eq('exploratory').all()
    assert out['statistics'][['p_value', 'fdr']].isna().all().all()
    assert out['coefficients'][['p_value', 'se', 'ci_low', 'ci_high']].isna().all().all()
    assert out['covariance'] == {}
    regular = run(y.loc[one], m.loc[one])
    assert regular['statistics'].p_value.isna().all()
    assert regular['coefficients'].estimate.isna().all()
    dup_y = pd.concat([y, y]); dup_m = pd.concat([m, m])
    dup_y.index = dup_m.index = [f'duplicate{i}' for i in range(len(dup_y))]
    doubled = run(dup_y, dup_m)
    assert doubled['statistics'].n_donors.eq(16).all()
    # CR1 includes (N-1)/(N-P): no assertion of exact p invariance.
    assert doubled['statistics'].df_denom.eq(15).all()
    bad = m.copy(); bad['sample'] = 'same_technical_label'
    with pytest.raises(ValueError, match='one biological donor'): run(y, bad)


def test_group_restriction_and_covariate_replication():
    y, m = fixture()
    m['celltype'] = 'T'
    out = run(y, m, group_column='celltype', group_value='T')
    assert len(out['design']) == len(m)
    with pytest.raises(ValueError, match='no cells'): run(y, m, group_column='celltype', group_value='missing')
    m['batch'] = np.where(m.donor == 'd0', 'rare', 'common')
    assert run(y, m)['statistics'].reason.isin(['unreplicated_covariate_level', 'unit_cell_or_cluster_leverage']).all()


def test_invert_table_columns_and_source_features():
    from sctidy.core.tidy_object import sctidy_object
    y, m = fixture()
    a = AnnData(y.to_numpy(), obs=m.copy(), var=pd.DataFrame(index=y.columns))
    kw = dict(response_scale='continuous_score', pseudotime_column='pt',
              donor_column='donor', sample_column='sample')
    excluded = ['confounded', 'null', 'null']
    for data, metadata, source in [(y, m, 'table'), (a, None, 'X')]:
        def stats(**options):
            return analyze(data, metadata, source=source, **kw, **options)['statistics']
        default = stats()
        pd.testing.assert_frame_equal(default, stats(invert=False))
        pd.testing.assert_frame_equal(default, stats(features=[], invert=True))
        actual = stats(features=excluded, invert=True)
        pd.testing.assert_frame_equal(actual, stats(features=['trend', 'interaction']))
        for ids in (None, y.columns, ['bad']):
            with pytest.raises(ValueError):
                stats(features=ids, invert=True)
        with pytest.raises(TypeError):
            stats(features=[], invert='yes')
    wrapped = sctidy_object(a).trajectory_sample_statistics(source='X', **kw, features=excluded, invert=True)
    pd.testing.assert_frame_equal(wrapped['statistics'], actual)
