import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import nbinom, chi2, poisson
from scipy.optimize import minimize_scalar
from sctidy.trajectory.monocle2_differential import (
    run_monocle2_differential_gene_test,
    select_monocle2_ordering_genes,
)


def fixture():
    counts = pd.DataFrame([[0, 2, 3, 9, 12, 15], [4]*6, [0]*6, [0, 0, 0, 3, 5, 8]],
                          index=['a', 'constant', 'zero', 'boundary'], columns=list('uvwxyz'))
    meta = pd.DataFrame({'type': ['A']*3+['B']*3}, index=counts.columns)
    sf = pd.Series([.5, 1, 2, .5, 1, 2], index=counts.columns)
    return counts, meta, sf


def test_likelihood_oracle_and_bh():
    x, m, sf = fixture()
    result = run_monocle2_differential_gene_test(x, m.iloc[::-1], cell_type_column='type',
                                    size_factors=sf.iloc[::-1], dispersion_function=lambda mean: .3)
    p = []
    for gene in x.index:
        y = np.rint(x.loc[gene]/sf).to_numpy()
        full_mu = np.repeat([y[:3].mean(), y[3:].mean()], 3)
        size = 1 if gene == 'zero' else 1/.3
        full = nbinom.logpmf(y, size, size/(size+full_mu)).sum()
        null = nbinom.logpmf(y, size, size/(size+y.mean())).sum()
        lr = 2*(full-null)
        assert result.loc[gene, 'LR'] == pytest.approx(lr, abs=1e-12)
        p.append(chi2.sf(lr, 1))
        for subset in (y[:3], y[3:], y):
            if subset.mean() > 0:
                optimum = minimize_scalar(lambda logmu: -nbinom.logpmf(
                    subset, size, size/(size+np.exp(logmu))).sum(), bounds=(-15, 10), method='bounded')
                assert np.exp(optimum.x) == pytest.approx(subset.mean(), rel=2e-5)
    from scipy.stats import false_discovery_control
    np.testing.assert_allclose(result.fdr, false_discovery_control(p))
    assert result.loc['zero', 'LR'] == 0


@pytest.mark.parametrize('bad', [
    [1+3j, 2+4j, 3+2j, 4+1j],
    [True, False, True, False], [-1., 2., 3., 4.],
    [np.nan, 2., 3., 4.], [np.inf, 2., 3., 4.],
])
@pytest.mark.parametrize('as_sparse', [False, True])
def test_count_validation_before_cast(bad, as_sparse):
    cells = list('abcd')
    values = np.asarray([bad])
    x = sparse.csr_matrix(values) if as_sparse else pd.DataFrame(values, index=['g'], columns=cells)
    ids = dict(gene_ids=['g'], cell_ids=cells) if as_sparse else {}
    m = pd.DataFrame({'celltype': ['x', 'x', 'y', 'y']}, index=cells)
    with pytest.raises(ValueError, match='counts must be finite nonnegative real'):
        run_monocle2_differential_gene_test(x, m, size_factors=pd.Series(1., index=cells),
                               dispersion_function=lambda mu: .3, **ids)


@pytest.mark.parametrize('dtype', [np.int64, np.float64])
def test_sparse_duplicates_are_actual_counts(dtype):
    cells = list('abcd')
    # Each pair of stored entries sums to one actual cell count.
    x = sparse.coo_matrix((np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=dtype),
                           (np.zeros(8, dtype=int), np.repeat(np.arange(4), 2))), shape=(1, 4))
    m = pd.DataFrame({'celltype': ['x', 'x', 'y', 'y']}, index=cells)
    kwargs = dict(size_factors=pd.Series(1., index=cells), dispersion_function=lambda mu: .3)
    actual = run_monocle2_differential_gene_test(x, m, gene_ids=['g'], cell_ids=cells, **kwargs)
    expected = run_monocle2_differential_gene_test(pd.DataFrame([[2, 4, 6, 8]], index=['g'], columns=cells), m, **kwargs)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.loc['g', 'raw_rounded_mean'] == 5.
    # Fractional entries are validated for integrality only after summation.
    fractional = sparse.coo_matrix(([.5]*8, (np.zeros(8, dtype=int), np.repeat(np.arange(4), 2))), shape=(1, 4))
    out = run_monocle2_differential_gene_test(fractional, m, gene_ids=['g'], cell_ids=cells, **kwargs)
    assert out.loc['g', 'mean'] == 1.


@pytest.mark.parametrize('as_sparse', [False, True])
def test_zero_raw_rounded_mean_nonzero_response_source_default(as_sparse):
    cells = list('abcd')
    values = np.array([[.1, .1, .4, .4], [0., 0., 0., 0.]])
    x = sparse.csr_matrix(values) if as_sparse else pd.DataFrame(values, index=['low', 'zero'], columns=cells)
    ids = dict(gene_ids=['low', 'zero'], cell_ids=cells) if as_sparse else {}
    m = pd.DataFrame({'celltype': ['x', 'x', 'y', 'y']}, index=cells)
    def no_hint(mu):
        pytest.fail('zero raw-rounded mean must not evaluate dispersion trend')
    out = run_monocle2_differential_gene_test(x, m, size_factors=pd.Series(.1, index=cells),
                                 dispersion_function=no_hint, count_mode='rounded_reference', **ids)
    y = np.array([1, 1, 4, 4])
    fitted = np.array([1, 1, 4, 4])
    lr = 2*(poisson.logpmf(y, fitted).sum() - poisson.logpmf(y, y.mean()).sum())
    # Independent finite-NB sequence approaches the source size=Inf limit.
    size = 1e7
    nb_lr = 2*(nbinom.logpmf(y, size, size/(size+fitted)).sum()
               - nbinom.logpmf(y, size, size/(size+y.mean())).sum())
    assert nb_lr == pytest.approx(lr, abs=3e-6)
    assert out.loc['low', 'LR'] == pytest.approx(lr, abs=1e-12)
    assert out.loc['low', 'p_value'] == pytest.approx(chi2.sf(lr, 1), abs=1e-12)
    assert out.loc['low', 'p_value'] < .05
    assert out.loc['low', 'mean'] == 2.5
    assert out.loc['low', 'raw_rounded_mean'] == 0.
    assert out.loc['low', 'size'] == np.inf
    assert out.loc['low', 'reason'] == 'source_default_size_infinite'
    assert np.isnan(out.loc['low', 'dispersion'])
    assert out.loc['zero', 'LR'] == 0.
    assert out.loc['zero', 'p_value'] == 1.
    assert np.isnan(out.loc['zero', 'size'])


@pytest.mark.parametrize('relative', [True, False])
def test_sparse_permutations_and_multigroup(relative):
    x, m, sf = fixture()
    m['type'] = pd.Categorical(['a', 'a', 'b', 'b', 'c', 'c'], categories=['unused', 'c', 'b', 'a'])
    kwargs = dict(cell_type_column='type', size_factors=sf, dispersion_function=lambda mu: .1+2/mu,
                  relative_expression=relative)
    a = run_monocle2_differential_gene_test(x, m, **kwargs)
    b = run_monocle2_differential_gene_test(sparse.csr_matrix(x.iloc[::-1, ::-1]), m.iloc[::-1],
                               gene_ids=x.index[::-1], cell_ids=x.columns[::-1], **kwargs)
    pd.testing.assert_frame_equal(a, b.loc[a.index], atol=1e-12, rtol=1e-12)
    assert (a.df == 2).all()


def test_round_hint_and_response():
    x = pd.DataFrame([[.5, 1.5, 2.5, 3.5]], index=['g'], columns=list('abcd'))
    m = pd.DataFrame({'celltype': ['a', 'a', 'b', 'b']}, index=x.columns)
    sf = pd.Series([1, 2, 1, 2], index=x.columns)
    hints = []
    result = run_monocle2_differential_gene_test(x, m, size_factors=sf,
                                   dispersion_function=lambda v: hints.append(v) or .5,
                                   count_mode='rounded_reference')
    assert hints == [2.]  # R/NumPy round: 0,2,2,4
    assert result.loc['g', 'mean'] == 1.25  # raw/sf then round: 0,1,2,2


@pytest.mark.parametrize('alpha', [0, -1, np.nan, np.inf, None])
def test_bad_dispersion_na_and_bh(alpha):
    x, m, sf = fixture()
    a = run_monocle2_differential_gene_test(x, m, cell_type_column='type', size_factors=sf,
                              dispersion_function=lambda mu: alpha)
    assert a.loc['a', ['LR', 'p_value', 'fdr']].isna().all()
    assert a.loc['zero', 'fdr'] == 1
    assert a.loc['a', 'reason'] is not None


def test_single_group_and_invalid_inputs():
    x, m, sf = fixture()
    m['type'] = 'only'
    a = run_monocle2_differential_gene_test(x, m, cell_type_column='type', size_factors=sf,
                              dispersion_function=lambda mu: .3)
    assert a.p_value.isna().all() and (a.df == 0).all()
    m.iloc[0, 0] = None
    with pytest.raises(ValueError, match='NA categorical'):
        run_monocle2_differential_gene_test(x, m, cell_type_column='type', size_factors=sf, dispersion_function=lambda mu: .3)
    m['type'] = [1, 1, 1, 2, 2, 2]
    with pytest.raises(ValueError, match='categorical'):
        run_monocle2_differential_gene_test(x, m, cell_type_column='type', size_factors=sf, dispersion_function=lambda mu: .3)
    for bad in [sf*0, sf.rename(index={'u': 'wrong'})]:
        with pytest.raises(ValueError):
            run_monocle2_differential_gene_test(x, m, cell_type_column='type', size_factors=bad, dispersion_function=lambda mu: .3)


def prepared_fixture(n=1100):
    genes = pd.Index([f'g{i}' for i in range(n)])
    cells = pd.Index(list('abcdef'))
    return dict(counts=np.tile([1, 2, 3, 1, 2, 3], (n, 1)), gene_ids=genes, cell_ids=cells,
                metadata=pd.DataFrame({'celltype': ['a']*3+['b']*3}, index=cells),
                size_factors=pd.Series(1., index=cells),
                feature_stats=pd.DataFrame({'mean_expression': np.linspace(1, 10, n),
                    'dispersion_empirical': np.linspace(1, 10, n), 'dispersion_fit': 1.}, index=genes),
                dispersion_fit={'status': 'ok', 'coefficients': {'asymptDisp': .2, 'extraPois': 1.}})


def test_selection_cap_fallback_dispersion_order_parameters():
    p = prepared_fixture()
    with pytest.warns(UserWarning, match='No significant'):
        a = select_monocle2_ordering_genes(p, max_variable_genes_for_de_test=12)
    # HVGs are ranked by empirical dispersion (descending), as in the R wrapper.
    assert a['highly_variable_genes'] == p['gene_ids'][::-1].tolist()
    assert a['de_genes'] == p['gene_ids'][::-1][:12].tolist()
    assert a['ordering_genes'] == p['gene_ids'][::-1][:1000].tolist()
    assert len(a['differential_test']) == 12
    with pytest.warns(UserWarning):
        b = select_monocle2_ordering_genes(p, mean_expression_cutoff=8,
                                          dispersion_threshold_multiplier=8,
                                          max_variable_genes_for_de_test=15)
    assert len(b['highly_variable_genes']) < len(a['highly_variable_genes'])
    assert len(b['de_genes']) == 15
    with pytest.raises(ValueError, match='no highly'):
        select_monocle2_ordering_genes(p, mean_expression_cutoff=100)
    for params in [dict(adjusted_p_value_cutoff=2), dict(max_variable_genes_for_de_test=0),
                   dict(mean_expression_cutoff=-1), dict(dispersion_threshold_multiplier=np.nan)]:
        with pytest.raises(ValueError):
            select_monocle2_ordering_genes(p, **params)


def test_relax_single_group_and_significance():
    p = prepared_fixture(12)
    p['metadata']['celltype'] = 'a'
    with pytest.warns(UserWarning) as notices:
        a = select_monocle2_ordering_genes(p, mean_expression_cutoff=15)
    assert len(notices) == 2
    assert a['hvg_selection']['relaxed']
    assert a['hvg_selection']['mean_expression_cutoff'] == 7.5
    assert a['selection_policy'] == 'HVG_fallback_DE_unavailable'
    assert a['differential_test'].fdr.isna().all()
    p['metadata']['celltype'] = ['a']*3+['b']*3
    p['counts'] = np.tile([1, 2, 1, 100, 120, 110], (12, 1))
    with pytest.warns(UserWarning, match='halved'):
        b = select_monocle2_ordering_genes(p)
    assert b['selection_policy'] == 'significant_DE'
    assert len(b['ordering_genes']) == 12


def test_constant_response_and_failed_only_bh_scope():
    x, m, sf = fixture()
    sf[:] = 1
    a = run_monocle2_differential_gene_test(x, m, cell_type_column='type', size_factors=sf,
                              dispersion_function=lambda mu: np.nan if mu > 5 else .3)
    assert a.loc['constant', 'LR'] == 0
    assert a.loc['constant', 'p_value'] == 1
    assert np.isnan(a.loc['a', 'fdr'])
    from scipy.stats import false_discovery_control
    valid = a.p_value.notna()
    np.testing.assert_allclose(a.loc[valid, 'fdr'], false_discovery_control(a.loc[valid, 'p_value']))


def test_dispersion_function_from_prepared_or_fit():
    import pickle
    from sctidy.trajectory.monocle2_preprocessing import monocle2_dispersion_function
    p = prepared_fixture(12)
    f = monocle2_dispersion_function(p)
    g = monocle2_dispersion_function(p['dispersion_fit'])
    mean = np.array([0.5, 1., 4.])
    np.testing.assert_array_equal(f(mean), .2 + 1. / mean)
    np.testing.assert_array_equal(g(mean), f(mean))
    assert pickle.loads(pickle.dumps(f))(2.) == f(2.)
    for bad in ({'status': 'unavailable', 'coefficients': None}, {'dispersion_fit': {'status': 'ok'}}):
        with pytest.raises(ValueError, match='unavailable'):
            monocle2_dispersion_function(bad)
    with pytest.raises(TypeError):
        monocle2_dispersion_function(None)
