# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Antoine COLLET

"""Non-regression tests for the bugs fixed in v0.7.0."""

import logging
import warnings

import covmats
import numpy as np
import pytest
import scipy as sp
from covmats._covariances import _build_kernel_preconditioner
from covmats._toeplitz import toeplitz_product

N = 6
_rng = np.random.default_rng(0)
_B = _rng.random((N, N))
A = _B @ _B.T + N * np.eye(N)
Q = np.linalg.inv(A)
A_SPARSE = sp.sparse.csc_array(A)


def exponential(d):
    return np.exp(-d)


def test_diagonal_setter_drops_cached_values() -> None:
    cov = covmats.CovViaDiagonal(np.ones(3))
    x = np.ones(3)
    cov.solve(x), cov.whiten(x), cov.colorize(x)
    cov.D = np.full(3, 4.0)
    np.testing.assert_allclose(cov.solve(x), 0.25)
    np.testing.assert_allclose(cov.whiten(x), 0.5)
    np.testing.assert_allclose(cov.colorize(x), 2.0)


def test_factor_setters_drop_the_matrix_given_at_creation() -> None:
    b = np.arange(1.0, N + 1)
    scf4 = covmats.sparse_cholesky_superlu(4.0 * A_SPARSE)

    chol = covmats.CovViaCholesky(np.linalg.cholesky(A), A)
    chol.L = 2.0 * chol.L
    np.testing.assert_allclose(chol.todense(), 4.0 * A)

    prec = covmats.CovViaPrecisionCholesky(np.linalg.cholesky(Q), Q)
    prec.L = 2.0 * prec.L
    np.testing.assert_allclose(prec.solve(b), 4.0 * Q @ b)
    np.testing.assert_allclose(prec.precision, 4.0 * Q)

    scf = covmats.sparse_cholesky_superlu(A_SPARSE)
    sparse = covmats.CovViaSparseCholesky(scf, A_SPARSE)
    np.testing.assert_allclose(sparse @ b, A @ b)
    sparse.scf = scf4
    np.testing.assert_allclose(sparse @ b, 4.0 * A @ b)

    sparse_prec = covmats.CovViaSparsePrecisionCholesky(scf, A_SPARSE)
    np.testing.assert_allclose(sparse_prec.solve(b), A @ b)
    sparse_prec.scf = scf4
    np.testing.assert_allclose(sparse_prec.solve(b), 4.0 * A @ b)
    np.testing.assert_allclose(sparse_prec.solve(np.eye(N)), 4.0 * A)


def test_singular_eigen_factorization() -> None:
    w, v = np.array([2.0, 1.0, 0.0, -1e-17]), np.eye(4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cov = covmats.CovViaEigenFactorization((w, v))
        x = np.ones(4)
        np.testing.assert_allclose(cov.whiten(x), [1 / np.sqrt(2), 1, 0, 0])
        np.testing.assert_allclose(cov.colorize(x), [np.sqrt(2), 1, 0, 0])
        np.testing.assert_allclose(cov.solve(x), [0.5, 1, 0, 0])
        np.testing.assert_allclose(cov.precision, np.diag([0.5, 1, 0, 0]))
        np.testing.assert_allclose(cov.get_diagonal(), w)
    assert cov.rank == 2
    assert cov.log_pdet == pytest.approx(np.log(2.0))


def test_eigen_factorization_solve_keeps_the_shape() -> None:
    cov = covmats.CovViaEigenFactorization(np.linalg.eigh(A))
    for shape in ((N,), (N, 1), (N, 3)):
        x = cov.solve(np.ones(shape))
        assert x.shape == shape
        np.testing.assert_allclose(A @ x, 1.0)


def test_sparse_representations_support_any_number_of_dimensions() -> None:
    scf = covmats.sparse_cholesky_superlu(A_SPARSE)
    x = _rng.random((2, 4, N))
    for cov in (
        covmats.CovViaSparseCholesky(scf),
        covmats.CovViaSparsePrecisionCholesky(scf),
    ):
        assert cov.sample_mvnormal([2, 4], random_state=0).shape == (2, 4, N)
        for name in ("whiten", "colorize", "colorize_adjoint"):
            func = getattr(cov, name)
            np.testing.assert_allclose(func(x)[1, 2], func(x[1, 2]))


def test_transposed_products() -> None:
    pts = _rng.random((40, 2))
    x, X = _rng.random(40), _rng.random((40, 3))
    kernel_cov = covmats.CovKernelAsLinop(pts, exponential, 1.0, nugget=0.1)
    fft_cov = covmats.CovKernelAsLinopViaFFT(exponential, 1.0, (8, 5), 2.0, nugget=0.1)
    for op in (kernel_cov, fft_cov):
        dense = op.todense()
        np.testing.assert_allclose(op.T @ x, dense @ x)
        np.testing.assert_allclose(op.rmatmat(X), dense @ X)
        np.testing.assert_allclose(op @ X, dense @ X)
    assert kernel_cov.count == 1 + 3 + 3
    assert kernel_cov.get_trace() == pytest.approx(40 * 1.1)
    assert sp.sparse.linalg.svds(kernel_cov, k=2)[1].size == 2

    scf = covmats.sparse_cholesky_superlu(A_SPARSE)
    np.testing.assert_allclose(scf.T @ np.ones(N), A @ np.ones(N))
    np.testing.assert_allclose(scf.rmatmat(np.eye(N)), A)


def test_explained_var_of_a_kernel_operator() -> None:
    cov = covmats.CovKernelAsLinop(_rng.random((30, 2)), exponential, 1.0)
    eig = covmats.eigen_factorize_cov_mat(cov, 5)
    assert 0.0 < covmats.get_explained_var(eig.eig_vals, cov).sum() < 1.0


@pytest.mark.parametrize("k", (1, 5, 30))
def test_preconditioner_with_duplicated_points(k) -> None:
    pts = np.repeat(_rng.random((20, 2)), 3, axis=0)
    M = _build_kernel_preconditioner(pts, exponential, k, nugget=0.1)
    C = covmats.CovKernelAsLinop(pts, exponential, 1.0, nugget=0.1).todense()
    # By construction, the row i of M solves C[ind, ind] x = e_i
    np.testing.assert_allclose(np.diag(M @ C), 1.0)


def test_preconditioner_warns_for_singular_matrices() -> None:
    pts = np.repeat(_rng.random((20, 2)), 3, axis=0)
    with pytest.warns(RuntimeWarning, match="not numerically positive definite"):
        M = _build_kernel_preconditioner(pts, np.ones_like, 5)
    assert np.all(np.isfinite(M.toarray()))


def test_solvers() -> None:
    pts = _rng.random((150, 2))
    cov = covmats.CovKernelAsLinop(pts, exponential, 0.5, nugget=0.1)
    b = _rng.random((150, 2))
    ref = np.linalg.solve(cov.todense(), b)
    for solver in ("auto", "cg", "gmres"):
        np.testing.assert_allclose(cov.solve(b, solver=solver), ref, rtol=1e-6)
    with pytest.raises(ValueError, match="`solver` must be"):
        cov.solve(b, solver="lu")
    with pytest.warns(RuntimeWarning, match="CG did not converge"):
        cov.solve(b, maxiter=1)


@pytest.mark.parametrize("solver", ("cg", "direct"))
def test_conditioning_inputs(solver) -> None:
    cov = covmats.CovViaCholesky(np.linalg.cholesky(A))
    H = np.eye(N)[:2]
    d = np.ones(2)
    ref = covmats.conditional_mean(cov, H, d, 0.1, solver=solver)
    for sparse_type in (sp.sparse.csr_array, sp.sparse.coo_matrix):
        res = covmats.conditional_mean(cov, sparse_type(H), d, 0.1, solver=solver)
        np.testing.assert_allclose(res, ref)
    with pytest.raises(ValueError, match="`obs_cov` has shape"):
        covmats.conditional_mean(
            cov, H, d, covmats.CovViaDiagonal([0.1]), solver=solver
        )


@pytest.mark.parametrize("beta", (2, 2.0, np.array(2.0), np.array([2.0])))
def test_drift_with_scalar_beta(beta) -> None:
    drift = covmats.DriftMatrix(np.ones((4, 1)), beta)
    np.testing.assert_array_equal(drift.get_values(np.ones(4)), np.full(4, 2.0))


def test_input_validation() -> None:
    with pytest.raises(ValueError, match="at least 2 members"):
        covmats.CovViaEnsemble(np.ones((1, 4)))
    with pytest.raises(ValueError, match="`pts` must have shape"):
        covmats.CovKernelAsLinop(np.arange(5.0), exponential, 1.0)


def test_root_logger_is_left_alone(monkeypatch) -> None:
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    cov = covmats.CovKernelAsLinop(_rng.random((30, 2)), exponential, 1.0)
    covmats.eigen_factorize_cov_mat(cov, 3)
    assert root.handlers == []


@pytest.mark.parametrize("shape", ((1,), (2,), (12,), (18, 1), (12, 7), (1, 2, 12)))
def test_toeplitz_with_optimized_fft_sizes(shape) -> None:
    pts = covmats.get_pts_coords_regular_grid(1.0, shape)
    dense = covmats.CovKernelAsLinop(pts, exponential, 3.0).todense()
    x = _rng.random(dense.shape[0])
    np.testing.assert_allclose(toeplitz_product(x, dense[0], shape), dense @ x)
