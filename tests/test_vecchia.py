# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Antoine COLLET

"""Tests for the Vecchia preconditioner."""

import warnings

import covmats
import numpy as np
import pytest
from covmats._covariances import (
    _build_vecchia_preconditioner,
    _find_previous_neighbors,
)
from scipy.spatial.distance import cdist


def exponential(d):
    return np.exp(-d)


def gaussian(d):
    return np.exp(-0.5 * d**2)


def matern32(d):
    return (1.0 + np.sqrt(3.0) * d) * np.exp(-np.sqrt(3.0) * d)


@pytest.mark.parametrize("n, k", ((1, 1), (5, 0), (5, 4), (300, 1), (300, 12)))
@pytest.mark.parametrize("is_sorted", (False, True))
def test_find_previous_neighbors(n, k, is_sorted) -> None:
    pts = np.random.default_rng(0).random((n, 2))
    if is_sorted:  # worst case: the predecessors are all on the same side
        pts = pts[np.argsort(pts[:, 0])]
    res = _find_previous_neighbors(pts, k)
    assert res.shape == (n - k, k)
    dist = cdist(pts, pts)
    for i in range(k, n):
        np.testing.assert_array_equal(res[i - k], np.argsort(dist[i, :i])[:k])


@pytest.mark.parametrize("nugget", (0.0, 0.1))
def test_exact_with_all_neighbors(nugget) -> None:
    pts = np.random.default_rng(0).random((60, 2))
    G = _build_vecchia_preconditioner(pts, exponential, k=60, nugget=nugget)
    C = covmats.CovKernelAsLinop(pts, exponential, 1.0, nugget=nugget).todense()
    np.testing.assert_allclose((G.T @ G) @ C, np.eye(60), atol=1e-9)


@pytest.mark.parametrize("k", (1, 2, 10))
def test_diagonal_and_sparsity(k) -> None:
    pts = np.random.default_rng(0).random((200, 3))
    G = _build_vecchia_preconditioner(pts, exponential, k=k, nugget=0.2)
    C = covmats.CovKernelAsLinop(pts, exponential, 1.0, nugget=0.2).todense()
    assert G.nnz == 200 * k - k * (k - 1) // 2
    # Property of the approximation: G C G^T has a unit diagonal
    np.testing.assert_allclose(np.diag(G @ C @ G.T), 1.0)


@pytest.mark.parametrize("kernel", (exponential, matern32))
@pytest.mark.parametrize("nugget", (1e-2, 1e-4, 0.0))
def test_solve_converges_quickly(kernel, nugget) -> None:
    rng = np.random.default_rng(0)
    pts, b = rng.random((1500, 2)), rng.random(1500)
    cov = covmats.CovKernelAsLinop(
        pts, kernel, 0.3, nugget=nugget, is_use_preconditioner=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = cov.solve(b, rtol=1e-8)
    assert cov.itercount() < 40
    assert np.linalg.norm(cov @ x - b) < 1e-6 * np.linalg.norm(b)


def test_all_representations_and_solvers() -> None:
    pts = covmats.get_pts_coords_regular_grid(1.0, (12, 10))
    kwargs: dict = {"nugget": 0.1, "is_use_preconditioner": True}
    b = np.random.default_rng(0).random((120, 2))
    ref = np.linalg.solve(
        covmats.CovKernelAsLinop(pts, exponential, 5.0, nugget=0.1).todense(), b
    )
    for preconditioner in ("vecchia", "local"):
        kwargs["preconditioner"] = preconditioner
        for cov in (
            covmats.CovKernelAsLinop(pts, exponential, 5.0, **kwargs),
            covmats.CovKernelAsLinopViaFFT(exponential, 1.0, (12, 10), 5.0, **kwargs),
            covmats.CovKernelAsLinopViaHMatrix(
                pts, exponential, 5.0, tol=1e-12, **kwargs
            ),
        ):
            for solver in ("auto", "cg", "gmres"):
                np.testing.assert_allclose(cov.solve(b, solver=solver), ref, rtol=1e-6)


def test_default_k_is_limited_by_the_number_of_points() -> None:
    for preconditioner in ("vecchia", "local"):
        cov = covmats.CovKernelAsLinop(
            np.random.default_rng(0).random((8, 2)),
            exponential,
            1.0,
            is_use_preconditioner=True,
            preconditioner=preconditioner,
        )
        np.testing.assert_allclose(cov @ cov.solve(np.ones(8)), 1.0)
    with pytest.raises(ValueError, match="must be lower or equal"):
        _build_vecchia_preconditioner(np.ones((4, 2)), exponential, k=5)
    with pytest.raises(ValueError, match="`preconditioner` must be"):
        covmats.CovKernelAsLinop(np.ones((4, 2)), exponential, 1.0, preconditioner="x")


def test_singular_local_matrices() -> None:
    # Duplicated points without nugget, and very smooth kernel
    pts = np.repeat(np.random.default_rng(0).random((100, 2)), 3, axis=0)
    G = _build_vecchia_preconditioner(pts, gaussian, k=20)
    assert np.all(np.isfinite(G.data))
    # Not a covariance kernel
    with pytest.warns(RuntimeWarning, match="not positive definite"):
        G = _build_vecchia_preconditioner(pts, lambda d: 1.0 + d, k=5)
    assert np.all(np.isfinite(G.data))
