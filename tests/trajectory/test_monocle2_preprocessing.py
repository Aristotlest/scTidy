import copy

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.trajectory.monocle2_preprocessing import (
    prepare_monocle2,
    select_monocle2_hvgs,
    calculate_monocle2_n_centers,
    _parametric_fit,
)
from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory


def fixture_counts(n=30, g=160):
    rng = np.random.default_rng(173)
    means = np.geomspace(.3, 60, g)
    size = 1/(.12+1.5/means)
    mu = means[:, None]*np.linspace(.6, 1.8, n)
    a = rng.negative_binomial(size[:, None], size[:, None]/(size[:, None]+mu))
    frame = pd.DataFrame(a, index=[f'g{i}' for i in range(g)], columns=[f'c{i}' for i in range(n)])
    meta = pd.DataFrame({'State': [0]*n, 'label': ['a']*(n//2)+['b']*(n-n//2),
                         'missing': [np.nan]*n}, index=frame.columns)
    return frame, meta


def prepare(frame, meta, **kwargs):
    kwargs.setdefault('min_cells', 0)
    return prepare_monocle2(frame, meta, ordering_genes=list(frame.index), **kwargs)


def test_hand_size_factors_moments_and_transform():
    frame = pd.DataFrame([[1, 2, 3], [2, 2, 0], [0, 0, 0]],
                         index=['a', 'b', 'z'], columns=['x', 'y', 'w'])
    meta = pd.DataFrame({'v': [0, np.nan, 4]}, index=['w', 'x', 'y'])
    out = prepare(frame, meta)
    factors = np.array([3., 4., 3.])/(36**(1/3))
    np.testing.assert_allclose(out['size_factors'], factors)
    norm = frame.to_numpy()/factors
    np.testing.assert_allclose(out['feature_stats'].normalized_mean, norm.mean(axis=1))
    np.testing.assert_allclose(out['feature_stats'].normalized_variance, norm.var(axis=1))
    empirical = max(0, (norm[0].var()-np.mean(1/factors)*norm[0].mean())/norm[0].mean()**2)
    assert out['feature_stats'].loc['a', 'dispersion_empirical'] == pytest.approx(empirical)
    assert np.isnan(out['feature_stats'].loc['z', 'dispersion_empirical'])
    assert out['feature_stats'].loc['z', 'normalized_mean'] == 0
    assert out['dropped_ordering_genes'].loc['z', 'reason'] == 'zero_variance'
    log = np.log2(norm[:2]+1)
    expected = (log-log.mean(axis=1, keepdims=True))/log.std(axis=1, ddof=1, keepdims=True)
    np.testing.assert_allclose(out['expression'], expected)
    pd.testing.assert_frame_equal(out['metadata'], meta.loc[frame.columns])
    assert out['dispersion_fit']['status'] == 'unavailable'


def test_sparse_dense_and_input_immutability():
    frame, meta = fixture_counts()
    original, original_meta = frame.copy(deep=True), meta.copy(deep=True)
    x = sparse.csc_matrix(frame.to_numpy())
    before = x.copy()
    dense = prepare(frame, meta)
    sp = prepare_monocle2(x, meta.iloc[::-1], gene_ids=frame.index, cell_ids=frame.columns,
                          ordering_genes=list(frame.index), min_cells=0)
    assert sparse.issparse(sp['counts'])
    assert sp['diagnostics']['sparse_preserved_until_selected_transform']
    pd.testing.assert_frame_equal(dense['expression'], sp['expression'])
    np.testing.assert_allclose(dense['feature_stats'].select_dtypes('number'),
                               sp['feature_stats'].select_dtypes('number'), equal_nan=True, rtol=1e-6, atol=1e-8)
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(meta, original_meta)
    assert (x != before).nnz == 0
    assert dense['dispersion_fit']['status'] == 'ok'
    assert dense['dispersion_fit']['converged']


def test_detection_strict_threshold_filter_alignment():
    frame = pd.DataFrame([[1, 2, 4], [0, 1, 1], [4, 2, 1]],
                         index=['a', 'b', 'c'], columns=['x', 'y', 'z'])
    meta = pd.DataFrame(index=frame.columns)
    out = prepare_monocle2(frame, meta, ordering_genes=['c', 'a'], min_expression=1, min_cells=2)
    assert out['gene_ids'].tolist() == ['a', 'c']
    assert out['ordering_genes'] == ['a', 'c']
    assert out['feature_stats'].num_cells_expressed.tolist() == [2, 0, 2]
    assert not out['feature_stats'].loc['b', 'retained']
    assert np.isnan(out['feature_stats'].loc['b', 'mean_expression'])
    np.testing.assert_allclose(out['size_factors'], np.array([5, 4, 5])/100**(1/3))
    with pytest.raises(ValueError, match='removed'):
        prepare_monocle2(frame, meta, ordering_genes=['b'], min_expression=1, min_cells=2)
    with pytest.raises(ValueError, match='no genes'):
        prepare_monocle2(frame, meta, ordering_genes=['a'], min_expression=4, min_cells=1)


def test_permutations():
    frame, meta = fixture_counts()
    original = prepare(frame, meta)
    perm = prepare(frame.iloc[::-1, ::-1], meta.sample(frac=1, random_state=3))
    np.testing.assert_allclose(original['size_factors'], perm['size_factors'].reindex(frame.columns))
    pd.testing.assert_frame_equal(original['metadata'], perm['metadata'].reindex(frame.columns))
    np.testing.assert_allclose(original['expression'], perm['expression'].reindex(index=original['expression'].index, columns=frame.columns))
    np.testing.assert_allclose(original['feature_stats'].dispersion_fit,
                               perm['feature_stats'].dispersion_fit.reindex(frame.index), equal_nan=True, rtol=1e-5)


@pytest.mark.parametrize('value', [np.nan, np.inf, -1, 1+2j, .4])
def test_bad_counts(value):
    frame, meta = fixture_counts(10, 10)
    frame = frame.astype(complex if np.iscomplexobj(value) else float)
    frame.iloc[0, 0] = value
    with pytest.raises(ValueError):
        prepare(frame, meta)
    with pytest.raises(ValueError):
        prepare_monocle2(sparse.csr_matrix(frame.to_numpy()), meta, ordering_genes=list(frame.index),
                          gene_ids=frame.index, cell_ids=frame.columns, min_cells=0)


def test_zero_cell_ids_shape_and_metadata():
    frame, meta = fixture_counts(10, 10)
    zero = frame.copy()
    zero.iloc[:, 0] = 0
    with pytest.raises(ValueError, match='zero-library'):
        prepare(zero, meta)
    dup = frame.copy()
    dup.columns = ['same']*10
    with pytest.raises(ValueError, match='unique'):
        prepare(dup, meta)
    badmeta = meta.copy()
    badmeta.index = ['same']*10
    with pytest.raises(ValueError, match='unique'):
        prepare(frame, badmeta)
    with pytest.raises(ValueError, match='barcodes'):
        prepare(frame, meta.iloc[:-1])
    with pytest.raises(ValueError, match='explicit'):
        prepare_monocle2(sparse.csr_matrix(frame), meta, ordering_genes=['g1'])
    with pytest.raises(ValueError):
        prepare_monocle2(frame, meta, ordering_genes=['g1', 'g1'])


def test_noninteger_explicit_mode_and_nonfinite_transform():
    frame, meta = fixture_counts(10, 10)
    frame = frame.astype(float)+.2
    out = prepare(frame, meta, count_mode='rounded_reference')
    totals = np.rint(frame).sum(axis=0)
    np.testing.assert_allclose(out['size_factors'], totals/np.exp(np.log(totals).mean()))
    out = prepare(frame, meta, count_mode='rounded_reference', relative_expression=False, scaling=False)
    np.testing.assert_allclose(out['expression'], np.log2(frame+1))
    frame.iloc[0, 0] = 0
    out = prepare(frame, meta, count_mode='rounded_reference', pseudocount=0)
    assert out['dropped_ordering_genes'].loc['g0', 'reason'] == 'nonfinite_log'


def test_filtered_zero_cell_and_budget():
    frame = pd.DataFrame([[2, 2, 0], [0, 0, 3]], index=['a', 'b'], columns=['x', 'y', 'z'])
    meta = pd.DataFrame(index=frame.columns)
    with pytest.raises(ValueError, match='zero-library'):
        prepare_monocle2(frame, meta, ordering_genes=['a'], min_cells=2)
    frame, meta = fixture_counts()
    with pytest.raises(MemoryError, match='memory'):
        prepare(frame, meta, max_memory_bytes=20)
    with pytest.raises(MemoryError, match='DDRTree/ordering estimated memory'):
        fit_monocle2_trajectory(frame, meta, ordering_genes=frame.index[:10], min_cells=0,
                                max_memory_bytes=1100000)


def test_dispersion_detection_thresholds_are_effective():
    frame = pd.DataFrame([[1, 1, 2, 5], [2, 1, 0, 0], [3, 1, 2, 5]],
                         index=['a', 'b', 'c'], columns=['w', 'x', 'y', 'z'])
    meta = pd.DataFrame(index=frame.columns)
    first = prepare(frame, meta)
    assert first['feature_stats'].dispersion_eligible.tolist() == [True, True, True]
    second = prepare(frame, meta, lower_detection_limit=1, dispersion_min_cells=1)
    assert second['feature_stats'].dispersion_eligible.tolist() == [True, False, True]
    third = prepare(frame, meta, lower_detection_limit=1, dispersion_min_cells=2)
    assert third['feature_stats'].dispersion_eligible.tolist() == [False, False, True]
    assert np.isnan(third['feature_stats'].loc['a', 'dispersion_empirical'])


def test_hvg_thresholds_and_explicit_relaxation():
    stats = pd.DataFrame({'mean_expression': [.1, .08, 2, 0],
                          'dispersion_empirical': [1, .6, 0, np.nan],
                          'dispersion_fit': [1, 1, 1, np.nan]}, index=list('abcd'))
    assert select_monocle2_hvgs(stats)['genes'] == ['a']
    assert select_monocle2_hvgs(stats, dispersion_threshold_multiplier=2)['genes'] == []
    relaxed = select_monocle2_hvgs(stats, relax_if_fewer_than=50)
    assert relaxed['genes'] == ['a', 'b'] and relaxed['relaxed']
    assert relaxed['mean_expression_cutoff'] == .05
    assert select_monocle2_hvgs(stats, mean_expression_cutoff=1)['genes'] == []


def test_parametric_gamma_identity_known_curve():
    means = np.geomspace(.1, 100, 80)
    empirical = .2+1.5/means
    empirical[-1] = 0
    coef, good, cooks, info = _parametric_fit(means, empirical, np.ones(len(means), bool))
    np.testing.assert_allclose(coef, [.2, 1.5], rtol=1e-6)
    assert not good[-1]  # zero empirical values retained in stats, not Gamma fit
    assert info['converged']


@pytest.mark.parametrize('kwargs', [dict(min_cells=True), dict(min_expression=np.nan),
                                      dict(dispersion_min_cells=-1), dict(scaling=1),
                                      dict(relative_expression='yes'), dict(remove_outliers=1),
                                      dict(pseudocount=-1), dict(count_mode='auto')])
def test_parameter_validation(kwargs):
    frame, meta = fixture_counts(10, 10)
    with pytest.raises(ValueError):
        prepare(frame, meta, **kwargs)


def test_duplicate_genes_bool_counts_and_postfilter_rounding():
    frame, meta = fixture_counts(10, 10)
    with pytest.raises(ValueError, match='counts must'):
        prepare(frame.astype(bool), meta)
    dup = frame.copy()
    dup.index = ['gene']*10
    with pytest.raises(ValueError, match='unique'):
        prepare(dup, meta)
    frame = frame.astype(float)
    frame.iloc[:, 0] = .2
    with pytest.raises(ValueError, match='zero-library'):
        prepare(frame, meta, count_mode='rounded_reference')


def test_ncenter_and_missing_automatic_selection():
    assert calculate_monocle2_n_centers(99) == 99
    assert calculate_monocle2_n_centers(100) == 100
    assert calculate_monocle2_n_centers(1000) == 120
    frame, meta = fixture_counts()
    with pytest.raises(ValueError, match='cell_type_column must exist'):
        fit_monocle2_trajectory(frame, meta)


def test_real_counts_to_ddrtree_order_and_plotnine():
    from sctidy.trajectory.monocle_trajectory_plotting import (
        prepare_monocle_trajectory,
        plot_monocle_trajectory,
    )
    frame, meta = fixture_counts()
    original = copy.deepcopy(meta)
    out = fit_monocle2_trajectory(frame, meta.iloc[::-1], ordering_genes=frame.index[10:90],
                                  min_cells=1, n_principal_points=6, max_iter=5, root_cell='c0')
    assert out['diagnostics']['backend'] == 'native_DDRTree_joint_optimization'
    assert len(out['nodes']) == 6 and len(out['edges']) == 5
    assert out['cells'].loc['c0', 'Pseudotime'] == 0
    assert np.isfinite(out['cells'].Pseudotime).all()
    assert out['cells']['metadata:State'].eq(0).all()
    assert out['cells']['missing'].isna().all()
    pd.testing.assert_frame_equal(meta, original)
    cells = out['cells']
    prepared = prepare_monocle_trajectory(cells[['x', 'y']], cells.drop(columns=['x', 'y', 'cell_id']),
                                          nodes=out['nodes'], edges=out['edges'])
    plot = plot_monocle_trajectory(prepared, color_column='Pseudotime')
    fig = plot.draw()
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


@pytest.mark.parametrize('blank', ['', ' ', '\t'])
def test_blank_ids_are_rejected(blank):
    from sctidy.trajectory.monocle2_trajectory import _ids as trajectory_ids
    frame, meta = fixture_counts(10, 40)
    bad = frame.copy()
    bad.index = [blank] + list(frame.index[1:])
    with pytest.raises(ValueError, match='non-blank'):
        prepare(bad, meta)
    with pytest.raises(ValueError, match='non-blank'):
        trajectory_ids(['c0', blank], 'cell_ids')
