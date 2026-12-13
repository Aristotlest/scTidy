"""Synthetic edge and patient design oracles."""
from itertools import permutations
from unittest.mock import patch
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
from sctidy.spatial.neighborhood_statistics import (
    spatial_neighborhood_enrichment as enrich,
    compare_spatial_neighborhoods as compare,
)


def fixture(labels=(0, 1, 0, 1), edges=((0, 1), (1, 2), (2, 3)), libraries=None):
    n = len(labels)
    obs = pd.DataFrame({'label': list(labels), 'slide': ['L'] * n if libraries is None else libraries},
                       index=[f'c{i:04}' for i in range(n)])
    a = ad.AnnData(sparse.csr_matrix((n, 1)), obs=obs)
    r = [i for i, j in edges] + [j for i, j in edges]
    c = [j for i, j in edges] + [i for i, j in edges]
    a.obsp['g'] = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return a


def run(a, **kw):
    return enrich(a, graph_key='g', library_column='slide', annotation_column='label',
                  n_permutations=kw.pop('n_permutations', 79), random_seed=kw.pop('random_seed', 32), **kw)


@pytest.mark.parametrize('edges,expected', [(((0, 1), (1, 2)), [0, 2, 0]),
                                           (((0, 1), (1, 2), (0, 2)), [1, 2, 0]),
                                           (((0, 1), (2, 3)), [0, 2, 0])])
def test_hand_counts_and_direct_loop_tails(edges, expected):
    a = fixture(edges=edges)
    pairs = [(0, 0), (0, 1), (1, 1)]
    result = run(a, type_pairs=pairs)
    assert result.observed_count.tolist() == expected
    rng = np.random.default_rng(32)
    def count(labels):
        return [sum((labels[i] == x and labels[j] == y) or (labels[i] == y and labels[j] == x)
                    for i, j in edges) for x, y in pairs]
    draws = np.array([count(rng.permutation(np.array([0, 1, 0, 1]))) for _ in range(79)])
    np.testing.assert_allclose(result.null_mean, draws.mean(axis=0))
    np.testing.assert_allclose(result.null_sd, draws.std(axis=0))
    for tail, operation in [('enrichment', np.greater_equal), ('depletion', np.less_equal)]:
        p = (1 + operation(draws, expected).sum(axis=0)) / 80
        np.testing.assert_array_equal(result[f'{tail}_p_value'], p)
        np.testing.assert_allclose(result[f'{tail}_fdr'], multipletests(p, method='fdr_bh')[1])
    np.testing.assert_allclose(result.effect, result.observed_count - draws.mean(axis=0))
    assert result.attrs['analysis']['family_size'] == 3


def test_dense_and_sparse_requests_match_with_strata_missing_and_unobserved_pairs():
    labels = ['A', 'B', None, 'C', 'D', 'A', 'C', 'B', 'A', 'B', 'C', 'D'] * 2
    a = fixture(labels, [(i, i + 1) for i in range(len(labels) - 1)])
    a.obs['block'] = np.arange(len(labels)) % 7
    pairs = [('D', 'B'), ('A', 'A'), ('C', 'B')]
    sparse_result = run(a, type_pairs=pairs, exchangeability_strata='block')
    full = run(a, exchangeability_strata='block')
    columns = ['observed_count', 'null_mean', 'null_sd', 'enrichment_p_value',
               'depletion_p_value', 'status', 'usable_edge_total']
    expected = full.set_index(['type_a', 'type_b']).loc[[tuple(sorted(p)) for p in pairs], columns]
    pd.testing.assert_frame_equal(sparse_result[columns], expected.reset_index(drop=True), check_exact=True)
    # Request order and explicit absent labels must not affect any raw counts.
    extended = run(a, type_pairs=pairs + [('E', 'D'), ('B', 'A'), ('C', 'A'),
                                          ('D', 'C'), ('D', 'D')], exchangeability_strata='block')
    pd.testing.assert_frame_equal(extended.iloc[:3][columns], sparse_result[columns], check_exact=True)
    assert extended.iloc[3].status == 'absent_type'


def test_exhaustive_triangle_constant_counts():
    a = fixture((0, 0, 1), ((0, 1), (0, 2), (1, 2)))
    oracle = []
    for perm in set(permutations([0, 0, 1])):
        oracle.append(sum(perm[i] != perm[j] for i, j in [(0, 1), (0, 2), (1, 2)]))
    result = run(a, type_pairs=[(0, 1)]).iloc[0]
    assert oracle == [2, 2, 2]
    assert result.observed_count == result.null_mean == 2
    assert result.null_sd == 0 and np.isnan(result.z)
    assert result.enrichment_p_value == result.depletion_p_value == 1
    assert result.edge_fraction_residual == 0


def test_missing_zero_unused_categories_and_denominator():
    a = fixture((0, None, 1, 1))
    a.obs['label'] = pd.Categorical(a.obs.label, categories=[0, 1, 7])
    r = run(a, type_pairs=[(0, 1), (7, 1)])
    assert r.usable_edge_total.eq(1).all()  # edge c2-c3 only
    assert r.n_graph_edges.eq(3).all()
    assert r.iloc[1].status == 'absent_type'
    assert np.isnan(r.iloc[1].edge_fraction_residual)
    assert r.iloc[1].observed_count == 0
    assert r.iloc[1].enrichment_p_value == r.iloc[1].depletion_p_value == 1
    assert len(run(a)) == 3  # unused category is only included if explicitly requested
    with pytest.raises(ValueError, match='missing'): run(a, missing='error')
    empty = run(fixture((None, None), ()), type_pairs=[(0, 1)])
    assert empty.status.eq('no_usable_edges').all()
    assert empty.z.isna().all() and empty.edge_fraction_residual.isna().all()
    assert empty.enrichment_p_value.eq(1).all()


def test_strata_and_missing_positions_direct_oracle():
    a = fixture((0, 1, 0, 1, None), ((0, 1), (1, 2), (2, 3), (3, 4)))
    a.obs['stratum'] = ['A', 'A', 'B', 'B', 'B']
    a.obs['block'] = ['one'] * 5
    r = run(a, exchangeability_strata=['stratum', 'block'], type_pairs=[(0, 1)]).iloc[0]
    rng = np.random.default_rng(32)
    values = []
    for _ in range(79):
        z = np.r_[rng.permutation([0, 1]), rng.permutation([0, 1]), -1]
        values.append(sum(z[i] != z[j] for i, j in [(0, 1), (1, 2), (2, 3)]))
    assert r.null_mean == pytest.approx(np.mean(values))
    assert r.null_sd == pytest.approx(np.std(values))
    assert r.enrichment_p_value == (1 + np.count_nonzero(np.array(values) >= 3)) / 80
    a.obs.loc['c0000', 'stratum'] = None
    with pytest.raises(ValueError, match='strata'): run(a, exchangeability_strata='stratum')


def test_validation_graph_and_library_boundaries():
    a = fixture(libraries=['x', 'x', 'y', 'y'], edges=((0, 1), (2, 3)))
    r = run(a)
    assert r.usable_edge_total.eq(1).all()
    for name, matrix, message in [
        ('asymmetry', [[0, 1], [0, 0]], 'symmetric'),
        ('nonbinary', [[0, .5], [.5, 0]], 'binary'),
        ('negative', [[0, -1], [-1, 0]], 'binary'),
        ('nan', [[0, np.nan], [np.nan, 0]], 'binary')]:
        b = fixture((0, 1), ((0, 1),)); b.obsp['g'] = sparse.csr_matrix(matrix)
        with pytest.raises(ValueError, match=message): run(b)
    loops = fixture((0, 1), ((0, 1),))
    w = loops.obsp['g'].tolil(); w.setdiag(1); loops.obsp['g'] = w.tocsr()
    pd.testing.assert_frame_equal(run(loops), run(fixture((0, 1), ((0, 1),))))
    crossed = fixture(libraries=['x', 'x', 'y', 'y'])
    with pytest.raises(ValueError, match='cross-library'): run(crossed)
    b = fixture(); b.obsp['g'] = b.obsp['g'].toarray()
    with pytest.raises(ValueError, match='sparse'): run(b)
    # Null never shuffles across libraries: homogeneous libraries remain homogeneous.
    b = fixture((0, 0, 1, 1), ((0, 1), (2, 3)), ['x', 'x', 'y', 'y'])
    r = run(b, type_pairs=[(0, 1)])
    assert r.null_mean.eq(0).all()


def test_reproducible_reordering_no_mutation_and_sparse_budget():
    a = fixture(); before = a.copy()
    state = np.random.get_state()
    result = run(a)
    pd.testing.assert_frame_equal(result, run(a))
    pd.testing.assert_frame_equal(result, run(a[[3, 1, 0, 2]].copy()))
    pd.testing.assert_frame_equal(a.obs, before.obs)
    assert (a.obsp['g'] != before.obsp['g']).nnz == 0
    assert np.array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]
    with patch('sctidy.spatial.neighborhood_statistics._graph', side_effect=AssertionError('graph allocated')):
        with pytest.raises(MemoryError): run(a, max_working_bytes=1)
    large = fixture([0, 1] * 5000, tuple((i, i+1) for i in range(9999)))
    with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense forbidden')):
        r = run(large, n_permutations=3, type_pairs=[(0, 1)], max_working_bytes=4_000_000)
    assert r.attrs['analysis']['estimated_numeric_workspace_bytes'] < 4_000_000
    assert run(a, n_permutations=2).attrs['analysis']['estimated_numeric_workspace_bytes'] == result.attrs['analysis']['estimated_numeric_workspace_bytes']


@pytest.mark.parametrize('kw', [dict(n_permutations=0), dict(n_permutations=True), dict(random_seed=-1),
    dict(random_seed=1.5), dict(missing='drop'), dict(type_pairs=[(0, 1), (1, 0)]),
    dict(type_pairs=[(None, 1)]), dict(exchangeability_strata=['unknown'])])
def test_argument_errors(kw):
    with pytest.raises(ValueError): run(fixture(), **kw)


def library_fixture(paired=False):
    # Explicit numeric residuals for an inference oracle, independent of enrichment code.
    n = 12
    meta = pd.DataFrame({'library': [f'L{i:02}' for i in range(n)],
                         'patient': [f'P{i:02}' for i in range(n)],
                         'sample': [f'S{i:02}' for i in range(n)],
                         'condition': ['A'] * 6 + ['B'] * 6,
                         'age': [2, 5, 3, 7, 1, 8, 3, 8, 5, 6, 4, 10],
                         'batch': ['x', 'y'] * 6})
    if paired: meta['patient'] = [f'P{i:02}' for i in range(6)] * 2
    y = np.array([.01, .03, -.02, .04, .02, -.01, .08, .12, .07, .10, .13, .09])
    stats = pd.DataFrame({'library': meta.library, 'type_a': 'T', 'type_b': 'B',
                          'observed_count': 30 + y * 100, 'null_mean': 30.,
                          'usable_edge_total': 100, 'edge_fraction_residual': y, 'status': 'ok'})
    return stats, meta


def compare_run(s, m, **kw):
    return compare(s, libraries=m, patient_column='patient', sample_column='sample',
                   condition_column='condition', reference='A', contrast='B',
                   design=kw.pop('design', 'independent'), **kw)


def hc3_oracle(y, x, index):
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    bread = np.linalg.inv(x.T @ x)
    h = np.sum((x @ bread) * x, axis=1)
    resid = y - x @ beta
    meat = x.T @ (x * ((resid / (1-h))**2)[:, None])
    se = np.sqrt(np.diag(bread @ meat @ bread))[index]
    df = len(y) - x.shape[1]
    ci = beta[index] + np.array([-1, 1]) * t.ppf(.975, df) * se
    p = 2 * t.sf(abs(beta[index]/se), df)
    return [beta[index], se, ci[0], ci[1], p], df


def check_oracle(result, y, x, index):
    vals, df = hc3_oracle(y, x, index)
    row = result['inference'].iloc[0]
    np.testing.assert_allclose(row[['coefficient', 'standard_error', 'ci_low', 'ci_high', 'p_value']].to_numpy(float), vals, rtol=1e-10)
    assert row.residual_df == df


def test_independent_matrix_oracle_covariates_and_copy():
    s, m = library_fixture(); sb, mb = s.copy(deep=True), m.copy(deep=True)
    r = compare_run(s, m, categorical_covariates=['batch'], numeric_covariates=['age'])
    x = np.column_stack([np.ones(12), m.condition.eq('B').astype(float), m.batch.eq('y').astype(float), m.age])
    check_oracle(r, s.edge_fraction_residual.to_numpy(), x, 1)
    assert r['inference'].iloc[0].n_patients == 12
    assert r['inference'].iloc[0].fdr == r['inference'].iloc[0].p_value
    pd.testing.assert_frame_equal(s, sb); pd.testing.assert_frame_equal(m, mb)
    rr = compare_run(s.iloc[::-1], m.iloc[::-1], categorical_covariates=['batch'], numeric_covariates=['age'])
    pd.testing.assert_frame_equal(r['inference'], rr['inference'])


def test_paired_patient_difference_oracle():
    s, m = library_fixture(True)
    r = compare_run(s, m, design='paired')
    y = s.edge_fraction_residual.to_numpy()[6:] - s.edge_fraction_residual.to_numpy()[:6]
    check_oracle(r, y, np.ones((6, 1)), 0)
    assert r['inference'].iloc[0].n_patients == 6
    assert r['inference'].iloc[0].n_model_observations == 6
    r = compare_run(s, m, design='paired', numeric_covariates=['age'])
    delta = m.age.to_numpy()[6:] - m.age.to_numpy()[:6]
    check_oracle(r, y, np.column_stack([np.ones(6), delta]), 0)


def test_duplicate_slices_do_not_inflate_patient_n_equal_not_weighted():
    s, m = library_fixture()
    dup_s = s.copy(); dup_s.library += '_slice'
    dup_m = m.copy(); dup_m.library += '_slice'
    ss, mm = pd.concat([s, dup_s]), pd.concat([m, dup_m])
    with pytest.raises(ValueError, match='technical'): compare_run(ss, mm)
    r = compare_run(ss, mm, library_replicates='equal')
    pd.testing.assert_frame_equal(r['inference'], compare_run(s, m)['inference'])
    assert r['patient_effects'].n_libraries.eq(2).all()
    # Same patient means even when slice graph sizes differ; no cell-count weights.
    dup_s['edge_fraction_residual'] += .01
    dup_s['usable_edge_total'] = 1000
    dup_s['null_mean'] = 300
    dup_s['observed_count'] = 300 + dup_s.edge_fraction_residual * 1000
    r = compare_run(pd.concat([s, dup_s]), mm, library_replicates='equal')
    np.testing.assert_allclose(r['patient_effects'].effect, s.edge_fraction_residual + .005)


def test_metadata_design_and_mapping_errors():
    s, m = library_fixture()
    for mm in [pd.concat([m, m.iloc[:1]]), m.iloc[1:], m.assign(patient='one'),
               m.assign(batch=m.condition), m.assign(sample='one')]:
        with pytest.raises(ValueError): compare_run(s, mm, categorical_covariates=['batch'])
    with pytest.raises(ValueError, match='duplicate'): compare_run(pd.concat([s, s.iloc[:1]]), m)
    with pytest.raises(ValueError, match='rank deficient'): compare_run(s, m.assign(age=1), numeric_covariates=['age'])
    with pytest.raises(ValueError, match='leverage'): compare_run(s, m.assign(batch=['single'] + ['other'] * 11), categorical_covariates=['batch'])
    with pytest.raises(ValueError): compare_run(s.iloc[:3], m.iloc[:3])
    s, m = library_fixture(True)
    with pytest.raises(ValueError, match='repeated patients'): compare_run(s, m)
    with pytest.raises(ValueError, match='incomplete'): compare_run(s.iloc[1:], m.iloc[1:], design='paired')
    with pytest.raises(ValueError, match='at least 2'): compare_run(s.iloc[[0, 6]], m.iloc[[0, 6]], design='paired')
    with pytest.raises(ValueError, match='categorical'): compare_run(s, m, design='paired', categorical_covariates=['batch'])
    with pytest.raises(ValueError, match='rank deficient'):
        compare_run(s, m.assign(age=[1,2,3,4,5,6]*2), design='paired', numeric_covariates=['age'])


@pytest.mark.parametrize('role', ['patient', 'sample', 'condition'])
@pytest.mark.parametrize('reserved', ['type_a', 'type_b', 'status', 'observed_count',
                                     'null_mean', 'usable_edge_total', 'edge_fraction_residual'])
def test_metadata_role_reserved_names_fail_before_merge(role, reserved):
    s, m = library_fixture()
    m = m.rename(columns={role: reserved})
    sb, mb = s.copy(deep=True), m.copy(deep=True)
    roles = {f'{name}_column': reserved if name == role else name
             for name in ['patient', 'sample', 'condition']}
    with patch.object(pd.DataFrame, 'merge', side_effect=AssertionError('merge reached')):
        with pytest.raises(ValueError, match=f'reserved names.*{reserved}'):
            compare(s, libraries=m, reference='A', contrast='B', design='independent', **roles)
    pd.testing.assert_frame_equal(s, sb)
    pd.testing.assert_frame_equal(m, mb)


@pytest.mark.parametrize('paired', [False, True])
def test_alternative_role_names_preserve_labels_and_provenance(paired):
    s, m = library_fixture(paired)
    design = 'paired' if paired else 'independent'
    baseline = compare_run(s, m, design=design)
    names = {'patient': 'donor_id', 'sample': 'specimen_id', 'condition': 'treatment'}
    m = m.rename(columns=names)
    mb = m.copy(deep=True)
    result = compare(s, libraries=m, patient_column=names['patient'], sample_column=names['sample'],
                     condition_column=names['condition'], reference='A', contrast='B', design=design)
    for key in ['patient_effects', 'inference']:
        pd.testing.assert_frame_equal(result[key], baseline[key])
    pd.testing.assert_frame_equal(result['library_effects'].rename(columns={v: k for k, v in names.items()}),
                                  baseline['library_effects'])
    for role, name in names.items():
        assert result['inference'].attrs['analysis'][role + '_column'] == name
    pd.testing.assert_frame_equal(m, mb)


@pytest.mark.parametrize('source', ['statistics', 'metadata'])
def test_duplicate_source_columns_fail_cleanly(source):
    s, m = library_fixture()
    if source == 'statistics':
        s = pd.concat([s, s[['type_a']]], axis=1)
    else:
        m = pd.concat([m, m[['patient']]], axis=1)
    sb, mb = s.copy(deep=True), m.copy(deep=True)
    with pytest.raises(ValueError, match='duplicate column names'):
        compare_run(s, m)
    pd.testing.assert_frame_equal(s, sb)
    pd.testing.assert_frame_equal(m, mb)


@pytest.mark.parametrize('column', ['label', 'slide', 'stratum'])
def test_duplicate_obs_columns_fail_before_graph_or_annotation_selection(column):
    a = fixture()
    a.obs['stratum'] = 'one'
    a.obs = pd.concat([a.obs, a.obs[[column]]], axis=1)
    before = a.obs.copy(deep=True)
    with patch('sctidy.spatial.neighborhood_statistics._graph', side_effect=AssertionError('graph reached')):
        # _native already rejects duplicate source columns before selection.
        with pytest.raises(ValueError, match='duplicate column names'):
            run(a, exchangeability_strata=['stratum'])
    pd.testing.assert_frame_equal(a.obs, before)


def test_undefined_not_dropped_real_zero_and_bh_full_family():
    s, m = library_fixture()
    zero = s.copy(); zero.type_b = 'zero'; zero.observed_count = 30; zero.edge_fraction_residual = 0
    absent = s.copy(); absent.type_b = 'absent'; absent.observed_count = absent.null_mean = 0
    absent.edge_fraction_residual = np.nan; absent.status = 'absent_type'
    r = compare_run(pd.concat([s, zero, absent]), m)
    ii = r['inference'].set_index('type_b')
    assert ii.loc['zero', 'coefficient'] == 0
    assert ii.loc['zero', 'status'] == 'zero_residual_variance'
    assert np.isnan(ii.loc['zero', 'p_value'])
    assert ii.loc['absent', 'status'] == 'undefined_patient_effect'
    assert ii.loc['B', 'fdr'] == pytest.approx(min(1, ii.loc['B', 'p_value'] * 3))
    assert r['patient_effects'].query("type_b == 'absent'").effect.isna().all()
    bad = s.copy(); bad.loc[0, 'edge_fraction_residual'] = 1
    with pytest.raises(ValueError, match='inconsistent'): compare_run(bad, m)
    # One undefined slice invalidates its patient, rather than silently changing denominator.
    s.loc[0, ['usable_edge_total', 'null_mean', 'observed_count']] = 0
    s.loc[0, 'edge_fraction_residual'] = np.nan; s.loc[0, 'status'] = 'no_usable_edges'
    assert compare_run(s, m)['inference'].iloc[0].status == 'undefined_patient_effect'
