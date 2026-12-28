# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Antoine COLLET

"""Covariance matrix of a field defined by a (discretized) SPDE."""

from __future__ import annotations

import importlib.util
import warnings
from functools import cached_property
from typing import Callable, List, Optional, Union

import numpy as np
import scipy as sp
from scipy.sparse.linalg import cg

from covmats._covariances import CovarianceMatrix
from covmats._sparse_helpers import SparseCholeskyFactor, sparse_cholesky_superlu
from covmats._types import ArrayLike, NDArrayFloat

_METHODS = ("auto", "amg", "cholesky")


def _is_amg_faster(K: sp.sparse.csr_array) -> bool:
    r"""
    Predict whether multigrid is faster than a sparse Cholesky factorization.

    The cost of Cholesky depends on its fill-in, i.e. on the size w of the separators of
    the graph of the matrix. It is estimated by the largest level set of a
    breadth-first search: :math:`w^2 / n` tends to 0 for 1D domains, is about 1 for 2D
    ones, and grows as :math:`n^{1/3}` for 3D ones. The thresholds come
    from benchmarks on regular grids:

    - 3D: multigrid is faster from ~4,000 points (14 times at 64,000 for a solve, and
      50 times for the setup);
    - 2D: Cholesky solves are faster up to ~400,000 points;
    - 1D: Cholesky is always faster.
    """
    n = K.shape[0]
    if n < 4000:
        return False
    # Start from a node at the border of the domain: the farthest one from the node 0
    node = 0
    for _ in range(2):
        order, predecessors = sp.sparse.csgraph.breadth_first_order(
            K, node, directed=False
        )
        node = order[-1]
    # Position in `order` of the parent of each node. A level ends where the parents of
    # the next nodes start to belong to it.
    position = np.empty(n, dtype=np.int64)
    position[order] = np.arange(order.size)
    parents = position[predecessors[order[1:]]]
    width, start, stop = 1, 0, 1  # the level is order[start:stop]
    while stop < order.size:
        start, stop = stop, 1 + int(np.searchsorted(parents, stop))
        width = max(width, stop - start)
    ratio = width**2 / order.size
    return ratio > 4.0 or (n > 400_000 and ratio > 0.1)


class CovViaSPDE(CovarianceMatrix):
    r"""
    Covariance of a field defined by a discretized stochastic partial differential eq.

    The field :math:`\mathbf{x}` is the solution of

    .. math::
        \mathbf{S} \mathbf{K}^{\alpha} \mathbf{x} = \mathbf{w}, \quad
        \mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})

    with :math:`\mathbf{K}` a sparse symmetric positive definite matrix, typically the
    discretization of :math:`\kappa^2 - \Delta`, :math:`\alpha \geq 1` an integer, and
    :math:`\mathbf{S}` a diagonal scaling (cell volumes, variance...). The precision
    and covariance matrices are

    .. math::
        \mathbf{Q} = \mathbf{K}^{\alpha} \mathbf{S}^2 \mathbf{K}^{\alpha}, \quad
        \mathbf{A} = \mathbf{Q}^{-1} =
        \mathbf{K}^{-\alpha} \mathbf{S}^{-2} \mathbf{K}^{-\alpha}

    It represents Matérn fields, see :cite:t:`lindgrenExplicitLinkGaussian2011`.

    Notes
    -----
    :math:`\mathbf{Q}` is never assembled nor factorized, unlike with
    :py:class:`CovViaSparsePrecisionCholesky`: all the operations are
    obtained from linear systems with :math:`\mathbf{K}`, which is much sparser and
    better conditioned. These systems are solved either by

    - the conjugate gradient preconditioned by algebraic multigrid
      (:cite:t:`bellPyAMGAlgebraicMultigrid2023`), whose memory and computation time are
      proportional to the number of points. It requires the optional dependency
      `pyamg` (``pip install covmats[amg]``);
    - a sparse Cholesky factorization of :math:`\mathbf{K}`, for which they increase
      much faster in 3D.

    Multigrid needs about 10 iterations for finite differences, and 15 to 40 for
    finite elements, but many more if the mesh has very flat elements. Prefer
    `method="cholesky"` in such a case.

    Whatever the method, :py:attr:`log_pdet` relies on the Cholesky factorization
    of :math:`\mathbf{K}`, computed on first access: it may be expensive for large 3D
    domains. As for :py:meth:`get_diagonal`, it solves one system per point.

    Examples
    --------
    >>> import numpy as np
    >>> import scipy as sp
    >>> import covmats
    >>> n = 50
    >>> laplacian = sp.sparse.diags_array(
    ...     [-np.ones(n - 1), np.full(n, 2.0), -np.ones(n - 1)], offsets=[-1, 0, 1]
    ... )
    >>> K = laplacian + 0.1 * sp.sparse.eye_array(n)
    >>> cov = covmats.CovViaSPDE(K, alpha=2)
    >>> Q = np.linalg.matrix_power(K.toarray(), 4)
    >>> np.allclose(cov.todense(), np.linalg.inv(Q))
    True
    >>> cov.sample_mvnormal(shape=[3], random_state=0).shape
    (3, 50)
    """

    __slots__: List[str] = [
        "_K",
        "_alpha",
        "_scaling",
        "_method",
        "_rtol",
        "_maxiter",
        "_amg_builder",
    ]

    def __init__(
        self,
        K: sp.sparse.sparray,
        alpha: int = 1,
        scaling: Union[float, ArrayLike] = 1.0,
        method: str = "auto",
        rtol: float = 1e-12,
        maxiter: int = 200,
        amg_builder: Optional[Callable] = None,
    ) -> None:
        r"""
        Initialize the instance.

        Parameters
        ----------
        K : sp.sparse.sparray
            Sparse symmetric positive definite matrix with shape (n, n).
        alpha : int, optional
            Power of :math:`\mathbf{K}`, by default 1.
        scaling : Union[float, ArrayLike], optional
            Diagonal of :math:`\mathbf{S}`: strictly positive scalar, or vector with
            shape (n,). By default 1.0.
        method : {"auto", "amg", "cholesky"}, optional
            How to solve the systems with :math:`\mathbf{K}`. "auto" (default) selects
            the one expected to be the fastest according to the sparsity
            pattern: "amg" for 3D domains and very large 2D ones, "cholesky" otherwise
            or if `pyamg` is not installed.
        rtol : float, optional
            Relative tolerance on the residual norm for "amg". By default 1e-12.
        maxiter : int, optional
            Maximum number of iterations for "amg". By default 200.
        amg_builder : Optional[Callable], optional
            Function building the multigrid hierarchy from a CSR matrix. By default
            ``pyamg.ruge_stuben_solver``, the most efficient one for finite differences
            and finite volumes. ``pyamg.smoothed_aggregation_solver`` is an
            alternative.
        """
        if method not in _METHODS:
            raise ValueError(f"`method` must be one of {_METHODS}, got {method!r}!")
        if int(alpha) != alpha or alpha < 1:
            raise ValueError(f"`alpha` must be an integer >= 1 (got {alpha})!")
        self._K = sp.sparse.csr_array(self._validate_sparse_matrix(K, "K"), dtype="d")
        self._K.sum_duplicates()
        n = self._K.shape[0]
        if abs(self._K - self._K.T).max() > 1e-10 * abs(self._K).max():
            raise ValueError("`K` must be symmetric!")
        self._alpha: int = int(alpha)
        self._scaling: NDArrayFloat = np.array(
            np.broadcast_to(np.asarray(scaling, dtype=np.float64), (n,))
        )
        if not np.all(np.isfinite(self._scaling) & (self._scaling > 0.0)):
            raise ValueError("`scaling` must be finite and strictly positive!")
        self._rtol, self._maxiter = rtol, maxiter
        self._amg_builder = amg_builder
        self._method: str = self._select_method(method)

        self.n_pts = n
        self._subspace_size = n
        self._rank = n
        super().__init__()

    def _select_method(self, method: str) -> str:
        """Resolve "auto", and check that pyamg is available if needed."""
        if method == "cholesky" or (method == "auto" and not _is_amg_faster(self._K)):
            return "cholesky"
        if self._amg_builder is not None or importlib.util.find_spec("pyamg"):
            return "amg"
        if method == "amg":
            raise ImportError(
                "`method='amg'` requires pyamg: `pip install covmats[amg]`."
            )
        warnings.warn(
            "Algebraic multigrid is expected to be faster than Cholesky for this "
            "matrix, but pyamg is not installed: `pip install covmats[amg]`. Use "
            "`method='cholesky'` to silence this warning.",
            stacklevel=3,
        )
        return "cholesky"

    def __getstate__(self) -> dict:
        """Drop the multigrid hierarchy, which is not picklable (built on demand)."""
        state = super().__getstate__()
        state.pop("_amg", None)
        return state

    @property
    def K(self) -> sp.sparse.csr_array:
        r"""Sparse matrix :math:`\mathbf{K}`."""
        return self._K

    @property
    def alpha(self) -> int:
        r"""Power of :math:`\mathbf{K}`."""
        return self._alpha

    @property
    def scaling(self) -> NDArrayFloat:
        r"""Diagonal of :math:`\mathbf{S}`, with shape (n,)."""
        return self._scaling

    @property
    def method(self) -> str:
        """Method used to solve the systems with K: "amg" or "cholesky"."""
        return self._method

    @cached_property
    def _scf(self) -> SparseCholeskyFactor:
        """Cholesky factorization of K."""
        return sparse_cholesky_superlu(self._K)

    @cached_property
    def _amg(self) -> sp.sparse.linalg.LinearOperator:
        """Multigrid preconditioner for K."""
        builder = self._amg_builder
        if builder is None:
            from pyamg import ruge_stuben_solver as builder
        # pyamg only supports 32 bits indices
        K = sp.sparse.csr_matrix(self._K)
        K.indices, K.indptr = K.indices.astype(np.int32), K.indptr.astype(np.int32)
        return builder(K).aspreconditioner()

    def _solve_K(self, b: NDArrayFloat) -> NDArrayFloat:
        r"""Return :math:`\mathbf{K}^{-1} \mathbf{b}`, with b (n,) or (n, m)."""
        if self._method == "cholesky":
            return self._scf.solve(b)
        if b.ndim == 2:
            return np.stack([self._solve_K(col) for col in b.T], axis=1)
        x, info = cg(
            self._K, b, rtol=self._rtol, atol=0.0, maxiter=self._maxiter, M=self._amg
        )
        if info != 0:
            warnings.warn(
                f"CG with multigrid did not converge in {self._maxiter} iterations. "
                "Try another `amg_builder`, or `method='cholesky'`.",
                RuntimeWarning,
                stacklevel=2,
            )
        return x

    def _apply_inv_power(self, b: NDArrayFloat) -> NDArrayFloat:
        r"""Return :math:`\mathbf{K}^{-\alpha} \mathbf{b}`."""
        b = np.asarray(b, dtype=np.float64)
        for _ in range(self._alpha):
            b = self._solve_K(b)
        return b

    def _apply_power(self, b: NDArrayFloat) -> NDArrayFloat:
        r"""Return :math:`\mathbf{K}^{\alpha} \mathbf{b}`."""
        for _ in range(self._alpha):
            b = self._K @ b
        return b

    def _scale(self, x: NDArrayFloat, power: int) -> NDArrayFloat:
        r"""Return :math:`\mathbf{S}^{power} \mathbf{x}`, with x (n,) or (n, m)."""
        s = self._scaling**power
        return s * x if x.ndim == 1 else s[:, None] * x

    def _on_last_axis(self, func: Callable, x: NDArrayFloat) -> NDArrayFloat:
        """Apply a function of (n, m) arrays along the last axis of x (..., n)."""
        return func(x.reshape(-1, self.n_pts).T).T.reshape(x.shape)

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        return self._apply_inv_power(self._scale(self._apply_inv_power(x), -2))

    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        r"""Return :math:`\mathbf{A}^{-1} \mathbf{b} = \mathbf{Q} \mathbf{b}`."""
        return self._apply_power(self._scale(self._apply_power(b), 2))

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        return self._on_last_axis(
            lambda w: self._apply_inv_power(self._scale(w, -1)), x
        )

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        return self._on_last_axis(
            lambda z: self._scale(self._apply_inv_power(z), -1), y
        )

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        return self._on_last_axis(lambda z: self._scale(self._apply_power(z), 1), x)

    @cached_property
    def _log_pdet(self) -> float:
        log_det_S = np.sum(np.log(self._scaling))
        return float(-2.0 * (log_det_S + self._alpha * self._scf.log_pdet))

    def get_diagonal(self, block_size: int = 256) -> NDArrayFloat:
        r"""
        Return the diagonal entries of the matrix (variances).

        It requires n solves: for large domains, prefer an estimation from samples.

        Parameters
        ----------
        block_size : int, optional
            Number of columns processed at once, to limit the memory. By default 256.
        """
        out = np.empty(self.n_pts)
        for start in range(0, self.n_pts, block_size):
            idx = np.arange(start, min(start + block_size, self.n_pts))
            E = np.zeros((self.n_pts, idx.size))
            E[idx, np.arange(idx.size)] = 1.0
            # A = Z^T Z with Z = S^-1 K^-alpha
            out[idx] = np.sum(self._scale(self._apply_inv_power(E), -1) ** 2, axis=0)
        return out

    def _todense(self) -> NDArrayFloat:
        return self._matvec(np.eye(self.n_pts))

    @property
    def precision(self) -> sp.sparse.csr_array:
        r"""Sparse precision matrix :math:`\mathbf{Q}` (assembled at each call)."""
        A = sp.sparse.csr_array(sp.sparse.diags_array(self._scaling))
        for _ in range(self._alpha):
            A = A @ self._K
        return sp.sparse.csr_array(A.T @ A)
