"""R oracles for estimate_maturity's numerical pieces (reference R 4.6.2, glmnet, base stats).

- the age clock (sklearn ElasticNetCV, l1_ratio 0.5, on reference-standardised values) at its
  cross-validated penalty == glmnet(x, y, alpha = 0.5, lambda = penalty, standardize = FALSE)
  (same objective: RSS / 2n + lambda * (alpha * |b|_1 + (1 - alpha) / 2 * |b|_2^2)). glmnet
  rescales a gaussian response to unit SD internally, which changes the elastic-net objective
  unless the SD is 1, so the oracle uses ages with population SD 1;
- Spearman rho of each gene with age (reference_rho) == cor(method = 'spearman').
Synthetic values only; R runs in a temporary directory with --vanilla.
"""
import os

import numpy as np
import pytest

from tests import _oracle, _paths
from sctidy.stats.maturity import _Clock, _L1_RATIO, _TypeReference, _spearman_with

pytestmark = pytest.mark.skipif(not os.path.exists(_paths.RSCRIPT),
                                reason=f'R reference Rscript missing: {_paths.RSCRIPT}')


def test_clock_matches_glmnet(tmp_path):
    rng = np.random.default_rng(0)
    n, p = 36, 60
    ages = np.repeat(np.linspace(50, 130, 12), 3) + rng.uniform(-3, 3, n)
    ages = (ages - ages.mean()) / ages.std() + 3.0      # population SD 1 (see module docstring)
    batches = np.tile(np.array(['D0', 'D1', 'D2'], dtype=object), 12)
    donors = np.array([f'd{i}' for i in range(n)], dtype=object)
    values = rng.normal(3, 1, (n, p))
    values[:, :8] += np.outer(ages - 3.0, rng.uniform(-1, 1, 8))
    clock = _Clock(_TypeReference(values, ages, batches, donors), np.arange(p))
    assert 0 < (clock.coef != 0).sum() < p
    z = (values - clock.mean) / clock.sd
    out = _oracle.run_r(
        'library(glmnet)\n'
        'x <- sctidy_in("x"); y <- sctidy_in("y"); lambda <- sctidy_in("lambda"); a <- sctidy_in("a")\n'
        'fit <- glmnet(x, y, family = "gaussian", alpha = a, lambda = lambda, standardize = FALSE,\n'
        '              intercept = TRUE, thresh = 1e-14, maxit = 1e7)\n'
        'sctidy_out("coef", as.numeric(as.matrix(coef(fit))))\n',
        inputs={'x': z, 'y': ages, 'lambda': np.array([clock.alpha]), 'a': np.array([_L1_RATIO])},
        packages={'glmnet': '5.2'}, workdir=tmp_path).outputs
    coef = _oracle.to_float(out['coef'])
    _oracle.compare('clock intercept', np.array([clock.intercept]), coef[:1], rtol=0, atol=2e-4)
    # sklearn stops at its default tol (1e-4): weights agree to ~1e-4
    _oracle.compare('clock weights', clock.coef, coef[1:], rtol=0, atol=2e-4)


def test_spearman_matches_r(tmp_path):
    rng = np.random.default_rng(1)
    ages = np.array([50.0, 50.0, 61.0, 70.0, 88.0, 90.0, 120.0])
    matrix = np.round(rng.normal(0, 1, (7, 5)), 1)
    matrix[:, 4] = 3.0                              # constant column -> NA
    out = _oracle.run_r(
        'age <- sctidy_in("age"); m <- sctidy_in("m")\n'
        'rho <- suppressWarnings(apply(m, 2, function(v) cor(age, v, method = "spearman")))\n'
        'sctidy_out("rho", unname(rho))\n',
        inputs={'age': ages, 'm': matrix}, workdir=tmp_path).outputs
    _oracle.compare('spearman gene vs age', _spearman_with(ages, matrix), _oracle.to_float(out['rho']),
                    rtol=1e-12, atol=1e-12)
