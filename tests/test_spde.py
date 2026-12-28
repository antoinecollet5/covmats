# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Antoine COLLET

"""Tests for the SPDE based covariance matrix."""

import copy
import importlib.util
import pickle

import covmats
import numpy as np
import pytest
import scipy as sp
from covmats._spde import _is_amg_faster

needs_pyamg = pytest.mark.skipif(
    importlib.util.find_spec("pyamg") is None, reason="pyamg is not installed"
)
METHODS = ("cholesky", pytest.param("amg", marks=needs_pyamg))


def get_operator(shape, kappa=0.5) -> sp.sparse.csr_array:
    """Finite difference discretization of kappa^2 - Laplacian on a regular grid."""
    n = int(np.prod(shape))
    K = sp.sparse.diags_array(np.broadcast_to(np.square(kappa), (n,)).astype(float))
    for i, size in enumerate(shape):
        main = np.full(size, 2.0)
        main[[0, -1]] = 1.0
        term = sp.sparse.eye_array(1)
        for j, m in enumerate(shape):
            block = (
                sp.sparse.diags_array(
                    [-np.ones(m - 1), main, -np.ones(m - 1)], offsets=[-1, 0, 1]
                )
                if i == j
                else sp.sparse.eye_array(m)
            )
            term = sp.sparse.kron(term, block)
        K = K + term
    return sp.sparse.csr_array(K)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("alpha", (1, 2, 3))
@pytest.mark.parametrize("shape", ((40,), (7, 6), (4, 3, 4)))
def test_against_dense(method, alpha, shape) -> None:
    rng = np.random.default_rng(0)
    n = int(np.prod(shape))
    K = get_operator(shape, kappa=rng.uniform(0.5, 1.0, n))  # non stationary
    s = rng.uniform(0.5, 2.0, n)
    cov = covmats.CovViaSPDE(K, alpha, s, method=method)
    assert (cov.method, cov.alpha) == (method, alpha)
    np.testing.assert_array_equal(cov.scaling, s)
    np.testing.assert_array_equal(cov.K.toarray(), K.toarray())

    op = np.diag(s) @ np.linalg.matrix_power(K.toarray(), alpha)
    Q = op.T @ op
    A = np.linalg.inv(Q)
    x, X = rng.standard_normal(n), rng.standard_normal((n, 3))
    tol: dict = {"rtol": 1e-7, "atol": 1e-9 * np.abs(A).max()}
    np.testing.assert_allclose(cov @ x, A @ x, **tol)
    np.testing.assert_allclose(cov @ X, A @ X, **tol)
    np.testing.assert_allclose(cov.T @ x, A @ x, **tol)
    np.testing.assert_allclose(cov.todense(), A, **tol)
    np.testing.assert_allclose(cov.get_diagonal(), np.diag(A), **tol)
    np.testing.assert_allclose(cov.get_diagonal(7), np.diag(A), **tol)
    np.testing.assert_allclose(cov.solve(x), Q @ x)
    np.testing.assert_allclose(cov.solve(X), Q @ X)
    np.testing.assert_allclose(cov.precision.toarray(), Q, atol=1e-12)
    assert cov.log_pdet == pytest.approx(np.linalg.slogdet(A)[1])
    assert cov.rank == cov.subspace_size == n

    # Transformations
    np.testing.assert_allclose(cov.colorize(x), np.linalg.solve(op, x), rtol=1e-7)
    np.testing.assert_allclose(cov.whiten(cov.colorize(x)), x, rtol=1e-6)
    assert cov.colorize(x) @ X[:, 0] == pytest.approx(
        x @ cov.colorize_adjoint(X[:, 0]), rel=1e-7
    )
    batch = rng.standard_normal((2, 4, n))
    for name in ("colorize", "colorize_adjoint", "whiten"):
        func = getattr(cov, name)
        np.testing.assert_allclose(func(batch)[1, 2], func(batch[1, 2]), rtol=1e-7)


@pytest.mark.parametrize("method", METHODS)
def test_use_with_scipy_and_conditioning(method) -> None:
    cov = covmats.CovViaSPDE(get_operator((6, 6)), 1, 0.7, method=method)
    x = np.random.default_rng(0).standard_normal(36)
    ref = sp.stats.multivariate_normal(np.zeros(36), cov.todense()).logpdf(x)
    assert sp.stats.multivariate_normal(np.zeros(36), cov).logpdf(x) == pytest.approx(
        ref
    )
    H = covmats.make_point_observation_operator([3, 20], 36)
    d = np.array([1.0, -1.0])
    dense = covmats.CovViaCholesky(np.linalg.cholesky(cov.todense()))
    np.testing.assert_allclose(
        covmats.conditional_mean(cov, H, d, 1e-2),
        covmats.conditional_mean(dense, H, d, 1e-2),
        atol=1e-7,
    )


@pytest.mark.parametrize("method", METHODS)
def test_serialization_after_use(method) -> None:
    cov = covmats.CovViaSPDE(get_operator((5, 5)), 2, method=method)
    x = np.ones(25)
    y = cov @ x
    for other in (copy.deepcopy(cov), pickle.loads(pickle.dumps(cov))):
        np.testing.assert_allclose(other @ x, y)


@pytest.mark.parametrize(
    "shape, expected",
    (
        ((6000,), False),
        ((60, 60), False),
        ((150, 150), False),
        ((8, 8, 8), False),
        ((20, 20, 20), True),
        ((700, 600), True),
    ),
)
def test_prediction_of_the_fastest_method(shape, expected) -> None:
    K = get_operator(shape)
    assert _is_amg_faster(K) == expected
    # The numbering of the points must not matter
    p = np.random.default_rng(0).permutation(K.shape[0])
    assert _is_amg_faster(sp.sparse.csr_array(K[p][:, p])) == expected


@needs_pyamg
def test_auto_selects_amg_in_3d() -> None:
    cov = covmats.CovViaSPDE(get_operator((17, 17, 17)))
    assert cov.method == "amg"
    x = np.random.default_rng(0).standard_normal(17**3)
    np.testing.assert_allclose(cov.solve(cov @ x), x, atol=1e-6)


@needs_pyamg
def test_non_convergence_warns() -> None:
    cov = covmats.CovViaSPDE(get_operator((20, 20), 0.01), method="amg", maxiter=1)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        cov.colorize(np.random.default_rng(0).standard_normal(400))


def test_custom_amg_builder() -> None:
    class Jacobi:
        def __init__(self, K) -> None:
            self.inv_d = 1.0 / K.diagonal()

        def aspreconditioner(self):
            return sp.sparse.diags_array(self.inv_d)

    K = get_operator((6, 6))
    cov = covmats.CovViaSPDE(K, method="amg", amg_builder=Jacobi)
    ref = covmats.CovViaSPDE(K, method="cholesky")
    np.testing.assert_allclose(cov @ np.ones(36), ref @ np.ones(36))


def test_without_pyamg(monkeypatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"covmats\[amg\]"):
        covmats.CovViaSPDE(get_operator((5, 5)), method="amg")
    with pytest.warns(UserWarning, match="pyamg is not installed"):
        cov = covmats.CovViaSPDE(get_operator((17, 17, 17)))
    assert cov.method == "cholesky"


@pytest.mark.parametrize(
    "params, match",
    (
        ({"method": "lu"}, "`method`"),
        ({"alpha": 0}, "`alpha`"),
        ({"alpha": 1.5}, "`alpha`"),
        ({"scaling": 0.0}, "`scaling`"),
        ({"scaling": np.nan}, "`scaling`"),
        ({"K": sp.sparse.csr_array(np.triu(np.ones((3, 3))))}, "symmetric"),
        ({"K": sp.sparse.csr_array(np.ones((3, 2)))}, "square"),
    ),
)
def test_invalid_inputs(params, match) -> None:
    kwargs: dict = {"K": get_operator((5,)), **params}
    with pytest.raises(ValueError, match=match):
        covmats.CovViaSPDE(**kwargs)
