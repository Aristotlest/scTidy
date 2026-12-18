"""Bounded synthetic/reference checks; no R dependency in Python acceptance."""
import numpy as np
import pytest
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components
from sctidy.trajectory import ddrtree as module
from sctidy.trajectory.ddrtree import ddrtree, _sqdist, _assign, _update, _tree, _memory_estimate


def test_offset_distances_and_assignments():
    points = np.array([[0., 1., 3.], [0., 2., -1.]])
    shifted = points + np.array([[1e8], [-1e8]])
    expected = np.sum((points.T[:, None] - points.T[None, :])**2, axis=2)
    np.testing.assert_array_equal(_sqdist(shifted, shifted), expected)
    for sigma in [.001, 2.]:
        r, cost = _assign(points, points, sigma)
        shifted_r, shifted_cost = _assign(shifted, shifted, sigma)
        np.testing.assert_allclose(r, shifted_r, atol=1e-15)
        assert cost == shifted_cost
    r, _ = _assign(np.array([[1e8, 1e8+1], [0., 0.]]),
                   np.array([[1e8, 1e8+1], [0., 0.]]), .001)
    np.testing.assert_array_equal(r, np.eye(2))


def test_budget_precedes_sparse_densification(monkeypatch):
    x = sparse.csr_matrix((100000, 100000))
    def forbidden(*args, **kwargs):
        raise AssertionError('densified before budget check')
    monkeypatch.setattr(type(x), 'toarray', forbidden)
    with pytest.raises(MemoryError, match='max_memory_bytes'):
        ddrtree(x, n_centers=5)


def test_budget_dense_override_and_components():
    x = np.arange(24.).reshape(3, 8)
    needed = _memory_estimate(3, 8, 3, 2)
    with pytest.raises(MemoryError, match='estimated memory'):
        ddrtree(x, n_centers=3, max_memory_bytes=needed-1)
    result = ddrtree(x, n_centers=3, max_iter=1, max_memory_bytes=needed)
    assert result['diagnostics']['estimated_memory_bytes'] == needed
    assert _memory_estimate(30, 8, 3, 2) > needed
    assert _memory_estimate(3, 80, 3, 2) > needed
    assert _memory_estimate(3, 8, 8, 2) > needed


@pytest.mark.parametrize('budget', [None, True, 0, 1.5])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match='max_memory_bytes'):
        ddrtree(np.arange(24.).reshape(3, 8), max_memory_bytes=budget)


@pytest.mark.parametrize('gamma', [1e-320, 1e20])
def test_pathological_gamma_is_diagnosed(gamma):
    with pytest.raises(ValueError, match='gamma|ill-conditioned'):
        ddrtree(np.arange(24.).reshape(3, 8), n_centers=3, gamma=gamma)


def test_kmeans_failure_is_not_convergence(monkeypatch):
    class FailedKMeans:
        def __init__(self, **kwargs):
            pass
        def fit(self, x):
            self.n_iter_ = self.max_iter = 300
            self.labels_ = np.arange(len(x)) % 3
            return self
    monkeypatch.setattr(module, 'KMeans', FailedKMeans)
    with pytest.raises(ValueError, match='KMeans initialization did not converge'):
        ddrtree(np.arange(24.).reshape(3, 8), n_centers=3)


def test_complete_block_equations_independent_of_woodbury():
    rng = np.random.default_rng(419)
    x = rng.normal(size=(5, 13))
    r = rng.uniform(.1, 1, size=(13, 5)); r /= r.sum(axis=1, keepdims=True)
    # Independent incidence matrix, not production _tree/Laplacian.
    incidence = np.zeros((4, 5))
    for row, (a, b) in enumerate([(0, 1), (1, 2), (1, 3), (3, 4)]):
        incidence[row, a], incidence[row, b] = 1, -1
    lap = incidence.T @ incidence
    gamma, lam = 3.2, 1.7
    h = np.block([[(1+gamma)*np.eye(13), -gamma*r],
                  [-gamma*r.T, gamma*np.diag(r.sum(axis=0)) + lam*lap]])
    response = linalg.solve(h, np.vstack([np.eye(13), np.zeros((5, 13))]), assume_a='pos')
    covariance = x @ response[:13] @ x.T
    _, vectors = linalg.eigh(covariance)
    projection = vectors[:, -2:] @ vectors[:, -2:].T
    w, z, y = _update(x, r, lap, 2, lam, gamma)
    np.testing.assert_allclose(w@w.T, projection, atol=2e-12)
    direct = linalg.solve(h, np.vstack([(w.T@x).T, np.zeros((5, 2))]), assume_a='pos')
    np.testing.assert_allclose(z.T, direct[:13], atol=2e-12)
    np.testing.assert_allclose(y.T, direct[13:], atol=2e-12)


def multibranch_fixture(imbalanced=False, noise=.01):
    rng = np.random.default_rng(314)
    lengths = [45, 14, 28, 38] if imbalanced else [30]*4
    angles = [0., 1.5, 3.2, 4.8]
    coords = np.hstack([np.array([[np.cos(a)], [np.sin(a)]]) *
                        np.linspace(.03, 2, n)[None, :]
                        for a, n in zip(angles, lengths)])
    # Isometric higher-dimensional embedding, known four-arm geometry.
    mixing, _ = np.linalg.qr(rng.normal(size=(5, 2)))
    x = mixing@coords + rng.normal(scale=noise, size=(5, coords.shape[1]))
    return x-x.mean(axis=1, keepdims=True)


@pytest.mark.parametrize('imbalanced,noise', [(False, .005), (True, .005), (True, .03)])
def test_bounded_multibranch_noise_stability(imbalanced, noise):
    x = multibranch_fixture(imbalanced, noise)
    leaves = []
    for seed in [11, 42, 73]:
        result = ddrtree(x, n_centers=17, sigma=.015, lambda_value=.4,
                         max_iter=65, tol=1e-5, random_seed=seed)
        degree = np.asarray(result['adjacency'].sum(axis=1)).ravel()
        leaves.append(int(np.sum(degree == 1)))
        assert connected_components(result['adjacency'], directed=False)[0] == 1
        assert len(result['edges']) == 16
        assert np.isfinite(result['Z']).all()
        assert np.max(np.diff(result['objective_vals'])) <= 1e-7
        np.testing.assert_allclose(result['R'].sum(axis=1), 1, atol=1e-12)
        # Every known arm remains represented, evaluated in input space (no ID/rotation oracle).
        recovered = result['W']@result['Y']
        assert np.max(np.min(_sqdist(x, recovered), axis=1)) < .7
    # Bounded aggregate, deliberately not identical topology for every random seed.
    assert all(3 <= count <= 6 for count in leaves), leaves
    assert sum(count == 4 for count in leaves) >= 2, leaves
