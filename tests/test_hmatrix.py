# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Antoine COLLET

"""Tests for the hierarchical matrix representation."""

import copy

import covmats
import numpy as np
import pytest
from covmats._hmatrix import _build_cluster_tree


def exponential(d):
    return np.exp(-d)


def gaussian(d):
    return np.exp(-0.5 * d**2)


def matern32(d):
    return (1.0 + np.sqrt(3.0) * d) * np.exp(-np.sqrt(3.0) * d)


def spherical(d):
    return np.where(d < 1.0, 1.0 - 1.5 * d + 0.5 * d**3, 0.0)


def rough(d):
    """Not compressible: everything must end up in dense blocks."""
    return np.where(d == 0.0, 1.0, 0.3 * np.sin(1e4 * d))


def _rel_err(approx, exact) -> float:
    return np.linalg.norm(approx - exact) / np.linalg.norm(exact)


@pytest.mark.parametrize("n_dim", (1, 2, 3))
@pytest.mark.parametrize("kernel", (exponential, gaussian, matern32))
@pytest.mark.parametrize("len_scale", (0.05, 0.5))
@pytest.mark.parametrize("tol", (1e-3, 1e-6, 1e-9))
def test_error_is_controlled(n_dim, kernel, len_scale, tol) -> None:
    pts = np.random.default_rng(1).random((1500, n_dim))
    exact = covmats.CovKernelAsLinop(pts, kernel, len_scale).todense()
    cov = covmats.CovKernelAsLinopViaHMatrix(pts, kernel, len_scale, tol=tol)
    dense = cov.todense()
    assert cov.tol == tol
    assert _rel_err(dense, exact) <= tol
    np.testing.assert_allclose(dense, dense.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(dense), cov.get_diagonal(), rtol=1e-14)


@pytest.mark.parametrize("n_dim", (1, 2, 3))
def test_kernel_with_discontinuous_derivative(n_dim) -> None:
    pts = np.random.default_rng(3).random((2000, n_dim))
    exact = covmats.CovKernelAsLinop(pts, spherical, 0.4).todense()
    cov = covmats.CovKernelAsLinopViaHMatrix(pts, spherical, 0.4, tol=1e-5)
    assert _rel_err(cov.todense(), exact) <= 5e-5


_rng = np.random.default_rng(0)
_GRID = covmats.get_pts_coords_regular_grid(1.0, (40, 40))


@pytest.mark.parametrize(
    "pts, kernel, len_scale",
    (
        (np.zeros((1, 2)), exponential, 1.0),
        (_rng.random((5, 3)), exponential, 1.0),
        (_rng.random((65, 1)), exponential, 1.0),  # leaves with padding
        (_GRID, exponential, 10.0),
        (_GRID, exponential, np.array([30.0, 2.0])),  # anisotropy
        (np.repeat(_rng.random((400, 2)), 4, axis=0), exponential, 0.3),  # duplicates
        (np.ones((300, 2)), exponential, 1.0),
        (np.c_[np.linspace(0, 1, 1000), np.zeros(1000)], exponential, 0.1),
        (np.arange(1000).reshape(-1, 1), exponential, 50),  # integers
        (_rng.random((1000, 2)), np.ones_like, 1.0),  # rank 1
        (_rng.random((1000, 2)), rough, 1.0),
        (_rng.random((1000, 2)), lambda d: 1e-20 * np.exp(-d), 0.3),  # small variance
        (
            np.vstack([_rng.normal(m, 1e-3, (300, 2)) for m in range(4)]),
            exponential,
            1.0,
        ),
    ),
)
def test_special_cases(pts, kernel, len_scale) -> None:
    exact = covmats.CovKernelAsLinop(pts, kernel, len_scale).todense()
    cov = covmats.CovKernelAsLinopViaHMatrix(pts, kernel, len_scale)
    dense = cov.todense()
    assert _rel_err(dense, exact) <= 1e-6
    x = np.random.default_rng(5).random((len(pts), 3))
    np.testing.assert_allclose(cov @ x, dense @ x, rtol=1e-10)
    np.testing.assert_allclose(cov @ x[:, 0], dense @ x[:, 0], rtol=1e-10)
    np.testing.assert_allclose(cov.T @ x[:, 0], dense @ x[:, 0], rtol=1e-10)


@pytest.mark.parametrize(
    "params", ({"eta": 0.5}, {"eta": 5.0}, {"leaf_size": 2}, {"max_rank": 1})
)
def test_parameters_do_not_change_the_accuracy(params) -> None:
    pts = np.random.default_rng(1).random((800, 2))
    exact = covmats.CovKernelAsLinop(pts, exponential, 0.3).todense()
    cov = covmats.CovKernelAsLinopViaHMatrix(pts, exponential, 0.3, **params)
    assert _rel_err(cov.todense(), exact) <= 1e-6


def test_compression() -> None:
    pts = np.random.default_rng(1).random((8000, 2))
    cov = covmats.CovKernelAsLinopViaHMatrix(pts, exponential, 0.3, tol=1e-4)
    assert cov.compression_ratio > 8.0
    assert cov.nbytes == pytest.approx(8 * 8000**2 / cov.compression_ratio)
    assert 1.0 < cov.mean_rank < 15.0
    # No far field at all
    tiny = covmats.CovKernelAsLinopViaHMatrix(pts[:10], exponential, 0.3)
    assert tiny.mean_rank == 0.0


def test_nugget_counters_and_solve() -> None:
    pts = np.random.default_rng(1).random((1200, 2))
    args = (pts, exponential, 0.3)
    exact = covmats.CovKernelAsLinop(*args, nugget=0.1).todense()
    b = np.random.default_rng(2).random(1200)
    for precond in (False, True):
        cov = covmats.CovKernelAsLinopViaHMatrix(
            *args, nugget=0.1, k=30, is_use_preconditioner=precond, tol=1e-10
        )
        assert _rel_err(cov.todense(), exact) <= 1e-10
        cov @ np.ones((1200, 3))
        assert cov.count == 3
        assert cov.get_trace() == pytest.approx(1200 * 1.1)
        assert _rel_err(cov.solve(b, rtol=1e-10), np.linalg.solve(exact, b)) < 1e-6


def test_reproducible_picklable_and_factorizable() -> None:
    pts = np.random.default_rng(1).random((700, 2))
    cov = covmats.CovKernelAsLinopViaHMatrix(pts, exponential, 0.3)
    same = covmats.CovKernelAsLinopViaHMatrix(pts, exponential, 0.3)
    x = np.random.default_rng(2).random(700)
    np.testing.assert_array_equal(cov @ x, same @ x)
    np.testing.assert_array_equal(cov @ x, copy.deepcopy(cov) @ x)
    eig = covmats.eigen_factorize_cov_mat(cov, 10, random_state=0)
    exact = np.linalg.eigvalsh(cov.todense())[::-1][:10]
    np.testing.assert_allclose(eig.eig_vals.ravel(), exact, rtol=1e-8)


@pytest.mark.parametrize(
    "params, match",
    (
        ({"tol": 0.0}, "`tol`"),
        ({"tol": 1.0}, "`tol`"),
        ({"eta": 0.0}, "`eta`"),
        ({"leaf_size": 1}, "`leaf_size`"),
        ({"max_rank": 0}, "`max_rank`"),
    ),
)
def test_invalid_parameters(params, match) -> None:
    with pytest.raises(ValueError, match=match):
        covmats.CovKernelAsLinopViaHMatrix(np.ones((4, 2)), exponential, 1.0, **params)


@pytest.mark.parametrize(
    "n_pts, leaf_size", ((1, 4), (4, 4), (5, 4), (800, 2), (1000, 7))
)
def test_cluster_tree(n_pts, leaf_size) -> None:
    pts = np.random.default_rng(1).random((n_pts, 2))
    tree = _build_cluster_tree(pts, leaf_size)
    assert tree.leaf_size <= leaf_size
    assert np.unique(tree.positions).size == n_pts
    np.testing.assert_array_equal(tree.pts[tree.positions], pts)
    for level in range(tree.depth + 1):
        clusters = tree.pts.reshape(-1, tree.cluster_size(level), 2)
        assert np.all(clusters >= tree.lower[level][:, None])
        assert np.all(clusters <= tree.upper[level][:, None])
