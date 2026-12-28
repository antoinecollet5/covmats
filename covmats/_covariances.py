# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Antoine COLLET

"""Provide covariance matrix representation."""

from __future__ import annotations

import abc
import logging
import warnings
from abc import abstractmethod
from functools import cached_property
from time import time
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy as sp
from numpy.random import Generator, RandomState
from scipy.sparse import csc_array, csr_array
from scipy.sparse.linalg import LinearOperator, cg, gmres
from scipy.spatial.distance import cdist

from covmats._helpers import (
    check_random_state,
    get_pts_coords_regular_grid,
)
from covmats._sparse_helpers import SparseCholeskyFactor, _PickleSafeLinearOperator
from covmats._toeplitz import (
    create_toepliz_first_row,
    toeplitz_circulant_spectrum,
    toeplitz_product_from_spectrum,
)
from covmats._types import ArrayLike, NDArrayFloat, NDArrayInt

logger = logging.getLogger(__name__)


class CallBack:
    """Represents a callback instance."""

    __slots__: List[str] = ["res"]

    def __init__(self) -> None:
        """Initialize the instance."""
        self.res: List[NDArrayFloat] = []

    def __call__(self, rk) -> None:
        self.res.append(rk)

    @property
    def itercount(self) -> int:
        """Return the number of times the callback as been called."""
        return len(self.res)

    def clear(self) -> None:
        """Delete all results."""
        self.res = []


class CovarianceMatrix(_PickleSafeLinearOperator, sp.stats.Covariance, abc.ABC):
    """
    Abstract representation of a covariance matrix.

    Calculations involving covariance matrices (e.g. data whitening, multivariate normal
    function evaluation) are often performed more efficiently using a decomposition of
    the covariance matrix instead of the covariance matrix itself. This class allows
    the user to construct an object representing a covariance matrix using any of
    several decompositions and perform calculations using a common interface.

    .. note::

        The `CovarianceMatrix` class cannot be instantiated directly. Instead, use
        one of the derived class:

        - :py:class:`CovViaDiagonal`
        - :py:class:`CovViaCholesky`
        - :py:class:`CovViaSparseCholesky`
        - :py:class:`CovViaPrecisionCholesky`
        - :py:class:`CovViaSparsePrecisionCholesky`
        - :py:class:`CovViaSPDE`
        - :py:class:`CovViaEigenFactorization`
        - :py:class:`CovViaEnsemble`


    Notes
    -----
    None of the :py:class:`Covariance` child implementation supports singular
    or indefinite covariance matrices. Otherwise, they would not be invertible,
    colorizing and whitening would not well defined.
    """

    __slots__ = [
        "_rank",
        "_n_pts",
        "_log_pdet",
        "_allow_singular",
        "_subspace_size",
    ]

    def __init__(self) -> None:
        """Initialize the instance."""
        # counters
        super().__init__("d", shape=(self.n_pts, self.n_pts))
        self.dtype = np.dtype("d")  # float64 for LinearOperator
        self._allow_singular = False  # must be invertible

    @property
    def n_pts(self) -> int:
        """Number of points in the domain (n)."""
        return self._n_pts

    @n_pts.setter
    def n_pts(self, n_pts: int) -> None:
        """Set the number of points in the domain (n)."""
        assert int(n_pts) > 0
        self._n_pts = n_pts

    @property
    def shape(self) -> Tuple[int, int]:
        """Shape of the covariance matrix (n, n)."""
        return (self.n_pts, self.n_pts)

    @shape.setter
    def shape(self, value: Tuple[int, int]) -> None:
        """Shape of the covariance matrix (n, n)."""
        pass

    @abstractmethod
    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        """Solve Ax = b, with A, the current covariance matrix instance."""

    @abstractmethod
    def get_diagonal(self) -> NDArrayFloat:
        """Return the diagonal entries of the matrix (variances) as a vector (n,)."""
        ...

    def get_trace(self) -> float:
        """Return the trace of the covariance matrix (sum of diagonal elements)."""
        return np.sum(self.get_diagonal()).item()

    @property
    def log_pdet(self) -> NDArrayFloat:
        """
        Log of the pseudo-determinant of the covariance matrix.

        Note
        ----

        In linear algebra and statistics, the pseudo-determinant [1] is the product of
        all non-zero eigenvalues of a square matrix. It coincides with the regular
        determinant when the matrix is non-singular.
        """
        return np.array(self._log_pdet)[()]

    @property
    def rank(self) -> NDArrayInt:
        """
        Rank of the covariance matrix.
        """
        return np.array(self._rank)[()]

    @property
    def subspace_size(self) -> int:
        """
        Subspace size of the covariance matrix.
        """
        return self._subspace_size

    @abstractmethod
    def _todense(self) -> NDArrayFloat:
        """
        Return an explicit dense representation of the covariance matrix.
        """
        ...

    def todense(self) -> NDArrayFloat:
        """Explicit dense representation of the covariance matrix with shape (n, n)."""
        return self._todense()

    @property
    def covariance(self) -> NDArrayFloat:
        """
        Explicit dense representation of the covariance matrix.

        Notes
        -----
        Alias for :py:meth:`CovarianceMatrix.todense()`.
        """
        return self.todense()

    @property
    @abstractmethod
    def precision(self) -> NDArrayFloat:
        """
        Explicit dense representation of the precision matrix with shape (n, n).
        """
        ...

    @staticmethod
    def _validate_cov_mat(A: Union[NDArrayFloat, sp.sparse.sparray], name: str) -> None:
        """Raise an error if the input array is not square and of real number values."""
        m, n = A.shape[-2:]
        if (
            m != n
            or A.ndim != 2
            or not (
                np.issubdtype(A.dtype, np.integer)
                or np.issubdtype(A.dtype, np.floating)
            )
        ):
            message = (
                f"The input `{name}` must be a square, "
                "two-dimensional array of real numbers."
            )
            raise ValueError(message)

    @staticmethod
    def _validate_dense_matrix(A: ArrayLike, name: str) -> NDArrayFloat:
        """Raise an error if the input array is not square and of real number values."""
        A = np.atleast_2d(A)
        CovarianceMatrix._validate_cov_mat(A, name)
        return A

    @staticmethod
    def _validate_sparse_matrix(A: sp.sparse.sparray, name: str) -> sp.sparse.sparray:
        """Raise an error if the input array is not square and of real number values."""
        CovarianceMatrix._validate_cov_mat(A, name)
        return A

    @staticmethod
    def _validate_dense_lower_triangle(A: ArrayLike, name: str) -> NDArrayFloat:
        if not np.allclose(A, np.tril(A)):
            message = f"The input `{name}` must be a lower-triangular matrix."
            raise ValueError(message)
        return np.asarray(A)

    @staticmethod
    def _validate_vector(A, name):
        """Raise an error if the input array is not a vector of real number values."""
        A = np.atleast_1d(A)
        if A.ndim != 1 or not (
            np.issubdtype(A.dtype, np.integer) or np.issubdtype(A.dtype, np.floating)
        ):
            message = (
                f"The input `{name}` must be a one-dimensional array of real numbers."
            )
            raise ValueError(message)
        return A

    def _rmatvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return A.T @ x."""
        return self._matvec(x)

    def _matmat(self, X: NDArrayFloat) -> NDArrayFloat:
        """Return A @ X."""
        return self._matvec(X)

    def _rmatmat(self, X: NDArrayFloat) -> NDArrayFloat:
        """Return A @ X."""
        return self._matmat(X)

    @abc.abstractmethod
    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """Perform a whitening transformation on data."""
        ...

    def whiten(self, x):
        """
        Perform a whitening transformation on data.

        "Whitening" ("white" as in "white noise", in which each frequency has equal
        magnitude) transforms a set of random variables into a new set of random
        variables with unit-diagonal covariance. When a whitening transform is applied
        to a sample of points distributed according to a multivariate normal
        distribution with zero mean, the covariance of the transformed sample is
        approximately the identity matrix :cite:p:`wikipediaWhiteningTransformation2025,
        novakGeneralizationColoringLinear2019`.

        Parameters
        ----------
        x : array_like
            An array of points. The last dimension must correspond with the
            dimensionality of the space, i.e., the number of columns in the
            covariance matrix.

        Returns
        -------
        x_ : array_like
            The transformed array of points.

        References
        ----------
        .. bibliography::
            :list: enumerated
            :filter: False

            novakGeneralizationColoringLinear2019
            wikipediaWhiteningTransformation2025

        Examples
        --------
        >>> import numpy as np
        >>> import scipy as sp
        >>> import covmats
        >>> rng = np.random.default_rng(0)
        >>> n = 3
        >>> A = rng.random(size=(n, n))
        >>> cov_array = A @ A.T  # make matrix symmetric positive definite
        >>> precision = np.linalg.inv(cov_array)
        >>> cov_object = covmats.CovViaPrecisionCholesky(
        ...     sp.linalg.cholesky(precision, lower=True)
        ... )
        >>> x = rng.multivariate_normal(np.zeros(n), cov_array, size=(10000))
        >>> x_ = cov_object.whiten(x)
        >>> np.cov(x_, rowvar=False)  # near-identity covariance
        array([[ 1.01556476,  0.00627465,  0.01532453],
               [ 0.00627465,  0.96778801, -0.00607417],
               [ 0.01532453, -0.00607417,  1.00023588]])

        """
        return self._whiten(np.asarray(x))

    @abc.abstractmethod
    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        """Perform a colorizing transformation on data."""
        ...

    def colorize(self, x):
        """
        Perform a colorizing transformation on data.

        "Colorizing" ("color" as in "colored noise", in which different
        frequencies may have different magnitudes) transforms a set of
        uncorrelated random variables into a new set of random variables with
        the desired covariance. When a coloring transform is applied to a
        sample of points distributed according to a multivariate normal
        distribution with identity covariance and zero mean, the covariance of
        the transformed sample is approximately the covariance matrix used
        in the coloring transform
        :cite:p:`wikipediaWhiteningTransformation2025,novakGeneralizationColoringLinear2019`.

        Parameters
        ----------
        x : array_like
            An array of points. The last dimension must correspond with the
            dimensionality of the space, i.e., the number of columns in the
            covariance matrix.

        Returns
        -------
        x_ : array_like
            The transformed array of points.

        References
        ----------
        .. bibliography::
            :list: enumerated
            :filter: False

            wikipediaWhiteningTransformation2025
            novakGeneralizationColoringLinear2019

        Examples
        --------
        >>> import numpy as np
        >>> import covmats
        >>> rng = np.random.default_rng(1638083107694713882823079058616272161)
        >>> n = 3
        >>> A = rng.random(size=(n, n))
        >>> cov_array = A @ A.T  # make matrix symmetric positive definite
        >>> cholesky = np.linalg.cholesky(cov_array)
        >>> cov_object = covmats.CovViaCholesky(cholesky)
        >>> x = rng.multivariate_normal(np.zeros(n), np.eye(n), size=(10000))
        >>> x_ = cov_object.colorize(x)
        >>> cov_data = np.cov(x_, rowvar=False)
        >>> np.allclose(cov_data, cov_array, rtol=3e-2)
        True
        """
        return self._colorize(np.asarray(x))

    @abc.abstractmethod
    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """Perform the adjoint (transpose) of the colorizing transformation."""
        ...

    def colorize_adjoint(self, y):
        r"""
        Perform the adjoint (transpose) of the colorizing transformation.

        If ``colorize(x) = L @ x`` (writing the colorizer as a linear map
        :math:`L` from white-noise space, dimension :py:attr:`subspace_size`,
        to data space, dimension :py:attr:`n_pts`), this returns
        :math:`L^T y`. It never squares or inverts the transform: this is
        `not` the whitening operation, and it is generally *not* equal to
        ``colorize`` even when `L` is square (unless `L` happens to be
        symmetric), since colorize is typically triangular, orthogonal-like,
        or a rectangular low-rank factor rather than symmetric.

        This is primarily useful for backpropagating gradients through a
        colorizing transform, e.g. when `x` (or a deterministic function of
        it, such as a gradual-deformation combination of several white
        noises) is itself the result of an upstream computation being
        differentiated: if ``field = cov.colorize(x)`` and ``grad_field`` is
        the gradient of some objective w.r.t. `field`, then
        ``cov.colorize_adjoint(grad_field)`` is the gradient of that
        objective w.r.t. `x`.

        Parameters
        ----------
        y : array_like
            An array of points in data space. The last dimension must equal
            :py:attr:`n_pts`.

        Returns
        -------
        y_ : array_like
            The transformed array, with its last dimension equal to
            :py:attr:`subspace_size`.

        Examples
        --------
        >>> import numpy as np
        >>> import covmats
        >>> rng = np.random.default_rng(0)
        >>> n = 4
        >>> A = rng.random(size=(n, n))
        >>> cov_array = A @ A.T + n * np.eye(n)
        >>> L = np.linalg.cholesky(cov_array)
        >>> cov = covmats.CovViaCholesky(L)
        >>> x = rng.standard_normal(n)
        >>> y = rng.standard_normal(n)
        >>> np.allclose(cov.colorize(x) @ y, x @ cov.colorize_adjoint(y))
        True
        """
        return self._colorize_adjoint(np.asarray(y))

    def sample_mvnormal(
        self,
        shape: Sequence[int],
        random_state: Optional[Union[int, RandomState, Generator]] = None,
    ) -> NDArrayFloat:
        r"""
        Draw samples from the multivariate normal N(0, A).

        Parameters
        ----------
        shape: Sequence[int]
            Number of random vectors to sample. The resulting array will be of shape
            (shape, n), n being the number of elements per random vector
            (the covariance) matrix has shape (n, n).
        random_state: Optional[Union[int, np.random.Generator, np.random.RandomState]]
            Pseudorandom number generator state used to generate resamples.
            If `random_state` is ``None`` (or `np.random`), the
            `numpy.random.RandomState` singleton is used.
            If `random_state` is an int, a new ``RandomState`` instance is used,
            seeded with `random_state`.
            If `random_state` is already a ``Generator`` or ``RandomState``
            instance then that instance is used. The default is None.

        Return
        ------
        X: The transformed array of points. It has shape (input shape, n), n being
        the number of elements per random vector (the covariance)
        matrix has shape (n, n).

        Examples
        --------
        >>> import numpy as np
        >>> import scipy as sp
        >>> import covmats
        >>> covd = covmats.CovViaDiagonal(np.array([5.0, 10.0, 15.0]))
        >>> rng_seed = 42
        >>> covd.sample_mvnormal(shape=[2], random_state=rng_seed)
        array([[ 1.11068661, -0.43723011,  2.50848692],
               [ 3.40559829, -0.74045799, -0.90680853]])
        >>> x = covd.sample_mvnormal(shape=[2, 4], random_state=rng_seed)
        >>> x
        array([[[ 1.11068661, -0.43723011,  2.50848692],
                [ 3.40559829, -0.74045799, -0.90680853],
                [ 3.53122721,  2.4268417 , -1.81826648],
                [ 1.21320114, -1.46545542, -1.80376358]],
        <BLANKLINE>
               [[ 0.54104409, -6.05032338, -6.68057804],
                [-1.25731314, -3.20285323,  1.21707469],
                [-2.03040356, -4.46609644,  5.67643327],
                [-0.50485116,  0.21354293, -5.518026  ]]])
        >>> x.shape
        (2, 4, 3)

        For the same seed, an equivalent :py:class:`CovViaCholesky`
        representation of the same (here diagonal) covariance matrix produces
        the exact same samples, since both draw the same underlying standard
        normal variates and apply mathematically equivalent colorizing
        transformations:

        >>> cov_cho = covmats.CovViaCholesky(sp.linalg.cholesky(covd.todense(),
        ... lower=True))
        >>> cov_cho.sample_mvnormal(shape=[2], random_state=rng_seed)
        array([[ 1.11068661, -0.43723011,  2.50848692],
               [ 3.40559829, -0.74045799, -0.90680853]])

        """
        # A 1D diagonal of a covariance matrix was passed
        return self._colorize(
            check_random_state(seed=random_state).standard_normal(
                size=(*shape, self.subspace_size)
            )
        )

    @classmethod
    def from_cholesky(self, *args):
        """Representation of a covariance provided via choleksy factorization.

        .. error::
            Removed from parent class, do not use.
        """
        raise NotImplementedError(
            "`from_cholesky` is not available, please instantiate"
            " with `CovViaCholesky(...)` directly!"
        )

    @classmethod
    def from_diagonal(self, *args):
        """Representation of a covariance provided via diagonal.

        .. error::
            Removed from parent class, do not use.
        """
        raise NotImplementedError(
            "`from_diagonal` is not available, please instantiate"
            " with `CovViaDiagonal(...)` directly!"
        )

    @classmethod
    def from_eigendecomposition(self, *args):
        """
        Representation of a covariance provided via eigendecomposition.

        .. error::
            Removed from parent class, do not use.
        """
        raise NotImplementedError(
            "`from_eigendecomposition` is not available, please instantiate"
            " with `CovViaEigenFactorization(...)` directly!"
        )

    @classmethod
    def from_precision(self, *args):
        """
        Return a representation of a covariance from its precision matrix.

        .. error::
            Removed from parent class, do not use.
        """
        raise NotImplementedError(
            "`from_precision` is not available, please instantiate"
            " with `CovViaPrecisionCholesky(...)` directly!"
        )


def _dot_diag(x: NDArrayFloat, d: NDArrayFloat):
    """
    Perform the dot product between x with shape (..., n) and d with shape (n).

    Parameters
    ----------
    x : NDArrayFloat
        Input array with shape (..., n).
    d : NDArrayFloat
        1D vector representing a the diagonal elements of a (n, n) diagonal matrix.

    Returns
    -------
    A @ x
    """
    # If d were a full diagonal matrix, x @ d would always do what we want.
    # Special treatment is needed for n-dimensional `d` in which each row
    # includes only the diagonal elements of a covariance matrix.
    return x * d if x.ndim < 2 else x * np.expand_dims(d, -2)


class CovViaDiagonal(CovarianceMatrix):
    r"""
    Representation of a covariance matrix via its diagonal.

    Attributes
    ----------
    diagonal : NDArrayFloat
        The diagonal elements of a diagonal matrix.

    Notes
    -----
    Let the diagonal elements of a diagonal covariance matrix :math:`D` be
    stored in the vector :math:`d`.

    When all elements of :math:`d` are strictly positive, whitening of a
    data point :math:`x` is performed by computing
    :math:`x \cdot d^{-1/2}`, where the inverse square root can be taken
    element-wise.
    :math:`\log\det{D}` is calculated as :math:`-2 \sum(\log{d})`,
    where the :math:`\log` operation is performed element-wise.


    Notes
    -----
    No null nor negative elements are allowed, otherwise the matrix would be
    singular or indefinite and consequently non invertible.


    Examples
    --------
    Prepare a symmetric positive definite covariance matrix ``A`` and a
    data point ``x``.

    >>> import numpy as np
    >>> import covmats
    >>> rng = np.random.default_rng()
    >>> n = 5
    >>> A = np.diag(rng.random(n))
    >>> x = rng.random(size=n)

    Extract the diagonal from ``A`` and create the `Covariance` object.

    >>> d = np.diag(A)
    >>> cov = covmats.CovViaDiagonal(d)

    Compare the functionality of the `Covariance` object against a
    reference implementations.

    >>> res = cov.whiten(x)
    >>> ref = np.diag(d**-0.5) @ x
    >>> np.allclose(res, ref)
    True
    >>> res = cov.log_pdet
    >>> ref = np.linalg.slogdet(A)[-1]
    >>> np.allclose(res, ref)
    True

    """

    __slots__ = ["_D", "_i_zero"]

    def __init__(self, diagonal: ArrayLike) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        diagonal : ArrayLike
            The diagonal elements of a diagonal matrix.
        """
        self.D = np.asarray(diagonal)
        super().__init__()

    @property
    def D(self) -> NDArrayFloat:
        """1D vector representing the diagonal elements of the covariance matrix."""
        return self._D

    @D.setter
    def D(self, D: ArrayLike) -> None:
        """
        Set the diagonal elements of the covariance matrix.

        Notes
        -----
        No null nor negative elements are allowed, otherwise the matrix would be
        singular or indefinite and consequently non invertible.
        """
        self._D = self._validate_vector(
            A=np.asarray(D, dtype=np.float64), name="diagonal"
        )
        nnv = np.count_nonzero(self.D < 0.0)
        if nnv != 0:
            raise ValueError(
                f"{nnv} negative values have been detected in `D` which "
                "means the matrix is indefinite and non invertible."
            )

        nnv = np.count_nonzero(self.D == 0.0)
        if nnv != 0:
            raise ValueError(
                f"{nnv} null values have been detected in `D` which "
                "means the matrix is singular and non invertible."
            )
        self.n_pts = np.size(self.D)
        self._subspace_size = self.n_pts
        self._rank: int = self.n_pts
        # Update the log pseudo determinant
        self._log_pdet = np.sum(np.log(self.D), axis=-1)
        # Drop values cached from a previous diagonal (they would be stale).
        for name in ("invD", "sqrtD", "sqrtinvD"):
            self.__dict__.pop(name, None)

    @cached_property
    def invD(self) -> NDArrayFloat:
        """Pseuso inverse of the diagonal."""
        return 1.0 / self.D

    @cached_property
    def sqrtD(self) -> NDArrayFloat:
        """Diagonal square roots for whitening and colorizing transformations."""
        return np.sqrt(self.D)

    @cached_property
    def sqrtinvD(self) -> NDArrayFloat:
        """Diagonal inverse square roots."""
        return np.sqrt(self.invD)

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        return self.get_diagonal() * x

    def _matmat(self, X: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the matrix X."""
        return self.get_diagonal()[:, np.newaxis] * X

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a whitening transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to whiten with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        return _dot_diag(x, self.sqrtinvD)

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a colorizing transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to colorize with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        return _dot_diag(x, self.sqrtD)

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """
        Perform the adjoint of the colorizing transformation.

        The colorizer is the diagonal (hence symmetric) matrix
        ``diag(sqrtD)``, so it is self-adjoint: this is identical to
        :py:meth:`CovViaDiagonal._colorize`.
        """
        return _dot_diag(y, self.sqrtD)

    def _todense(self) -> NDArrayFloat:
        return np.apply_along_axis(np.diag, -1, self.D)

    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        """Solve Ax = b, with A, the current covariance matrix instance."""

        return self.invD * b if b.ndim < 2 else (self.invD)[:, np.newaxis] * b

    def get_diagonal(self) -> NDArrayFloat:
        """Return the diagonal entries of the matrix (variances)."""
        return self.D

    @property
    def precision(self) -> NDArrayFloat:
        """
        Explicit dense representation of the precision matrix.
        """
        return np.diag(self.invD)


class CovViaCholesky(CovarianceMatrix):
    r"""
    Representation of a covariance via a Cholesky factorization.

    Parameters
    ----------
    cholesky : array_like
        The lower triangular Cholesky factor of the covariance matrix.

    Notes
    -----
    Let the covariance matrix be :math:`A` and :math:`L` be the lower
    Cholesky factor such that :math:`L L^T = A`.
    Whitening of a data point :math:`x` is performed by computing
    :math:`L^{-1} x`. :math:`\log\det{A}` is calculated as
    :math:`2tr(\log{L})`, where the :math:`\log` operation is performed
    element-wise.

    This `Covariance` class does not support singular covariance matrices
    because the Cholesky decomposition does not exist for a singular
    covariance matrix.

    Examples
    --------
    Prepare a symmetric positive definite covariance matrix ``A`` and a
    data point ``x``.

    >>> import numpy as np
    >>> import covmats
    >>> rng = np.random.default_rng()
    >>> n = 5
    >>> A = rng.random(size=(n, n))
    >>> A = A @ A.T  # make the covariance symmetric positive definite
    >>> x = rng.random(size=n)

    Perform the Cholesky decomposition of ``A`` and create the
    `Covariance` object.

    >>> L = np.linalg.cholesky(A)
    >>> cov = covmats.CovViaCholesky(L)

    Compare the functionality of the `Covariance` object against
    reference implementation.

    >>> from scipy.linalg import solve_triangular
    >>> res = cov.whiten(x)
    >>> ref = solve_triangular(L, x, lower=True)
    >>> np.allclose(res, ref)
    True
    >>> res = cov.log_pdet
    >>> ref = np.linalg.slogdet(A)[-1]
    >>> np.allclose(res, ref)
    True

    """

    __slots__ = ["_L", "_covariance"]

    def __init__(self, L: ArrayLike, covariance: Optional[ArrayLike] = None) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        L : NDArrayFloat
            Lower triangle of the covariance matrix Cholesky factorization.
        covariance : Optional[NDArrayFloat], optional
            Dense covariance matrix, by default None
        """
        self.L = np.asarray(L)
        super().__init__()
        if covariance is not None:
            self._covariance = self._validate_dense_matrix(covariance, "covariance")

    @property
    def L(self) -> NDArrayFloat:
        """Lower triangle of the covariance matrix Cholesky factorization."""
        return self._L

    @L.setter
    def L(self, L: NDArrayFloat) -> None:
        """Set the lower triangle of the covariance matrix Cholesky factorization."""
        self._L = self._validate_dense_lower_triangle(
            self._validate_dense_matrix(L, "L"), "L"
        )
        # The dense matrix given at creation (if any) belongs to the previous factor
        self._covariance: Optional[NDArrayFloat] = None
        self._log_pdet = 2 * np.log(np.diag(self._L)).sum(axis=-1)
        self.n_pts = np.shape(self.L)[0]
        self._subspace_size = self.n_pts
        self._rank = self.n_pts

    @property
    def precision(self) -> NDArrayFloat:
        """
        Explicit dense representation of the precision matrix.
        """
        return self.solve(np.eye(self.n_pts))

    def _todense(self) -> NDArrayFloat:
        if self._covariance is not None:
            return self._covariance
        return self.L @ self.L.T

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        return np.linalg.multi_dot([self.L, self.L.T, x])

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a whitening transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to whiten with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        m = x.T.shape[0]
        res = sp.linalg.solve_triangular(self.L, x.T.reshape(m, -1), lower=True)
        return res.reshape(x.T.shape).T

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        return x @ self.L.T

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """
        Perform the adjoint of the colorizing transformation.

        ``colorize(x) = x @ L.T`` (i.e. ``L @ x`` for a single vector), so
        its adjoint is ``y @ L`` (i.e. ``L.T @ y`` for a single vector).
        """
        return y @ self.L

    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        """Solve Ax = b, with A, the current covariance matrix instance."""
        return sp.linalg.cho_solve((self.L, True), b)

    def get_diagonal(self) -> NDArrayFloat:
        """Return the diagonal entries of the matrix (variances)."""
        return np.sum((self.L**2), axis=1)


class CovViaSparseCholesky(CovarianceMatrix):
    r"""
    Representation of a covariance via a sparse Cholesky factorization.

    Notes
    -----
    Let the covariance matrix be :math:`A` and :math:`L` be the lower
    Cholesky factor such that :math:`L L^T = A`.
    Whitening of a data point :math:`x` is performed by computing
    :math:`L^{-1} x`. :math:`\log\det{A}` is calculated as
    :math:`2tr(\log{L})`, where the :math:`\log` operation is performed
    element-wise.

    This `Covariance` class does not support singular covariance matrices
    because the Cholesky decomposition does not exist for a singular
    covariance matrix.

    Examples
    --------
    Prepare a symmetric positive definite covariance matrix ``A`` and a
    data point ``x``.

    >>> import numpy as np
    >>> import covmats
    >>> rng = np.random.default_rng()
    >>> n = 5
    >>> A = rng.random(size=(n, n))
    >>> A = A @ A.T  # make the covariance symmetric positive definite
    >>> x = rng.random(size=n)

    Perform the Cholesky decomposition of ``A`` and create the
    `Covariance` object.

    >>> L = np.linalg.cholesky(A)
    >>> cov = covmats.CovViaCholesky(L)

    Compare the functionality of the `Covariance` object against
    reference implementation.

    >>> from scipy.linalg import solve_triangular
    >>> res = cov.whiten(x)
    >>> ref = solve_triangular(L, x, lower=True)
    >>> np.allclose(res, ref)
    True
    >>> res = cov.log_pdet
    >>> ref = np.linalg.slogdet(A)[-1]
    >>> np.allclose(res, ref)
    True

    """

    __slots__ = ["_scf", "_sparse_covariance"]

    def __init__(
        self,
        scf: SparseCholeskyFactor,
        sparse_covariance: Optional[sp.sparse.sparray] = None,
    ) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        scf : SparseCholeskyFactor
            Lower triangle of the sparse covariance matrix Cholesky factorization.
        sparse_covariance : Optional[sp.sparse.sparray], optional
            Sparse covariance matrix, by default None
        """
        self.scf = scf
        if sparse_covariance is not None:
            self._sparse_covariance = self._validate_sparse_matrix(
                sparse_covariance, name="sparse_covariance"
            )
        super().__init__()

    @property
    def scf(self) -> SparseCholeskyFactor:
        return self._scf

    @scf.setter
    def scf(self, scf: SparseCholeskyFactor) -> None:
        self._scf = scf
        # The matrix given at creation (if any) belongs to the previous factor
        self._sparse_covariance: Optional[sp.sparse.sparray] = None
        self._n_pts = self._scf.L.shape[0]
        self._log_pdet = self._scf.log_pdet
        self._subspace_size = self.n_pts
        self._rank = self._n_pts

    def _todense(self):
        return self.scf.todense()

    @property
    def precision(self) -> NDArrayFloat:
        """
        Explicit dense representation of the precision matrix.
        """
        return self.scf.inv()

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        if self._sparse_covariance is not None:
            return self._sparse_covariance @ x
        return self.scf @ x

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a whitening transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to whiten with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        return self.scf.whiten(x)

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        return self.scf.colorize(x)

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """
        Perform the adjoint of the colorizing transformation.

        See :py:meth:`SparseCholeskyFactor.colorize_adjoint`, and
        :py:meth:`CovViaCholesky._colorize_adjoint` for the dense equivalent.
        """
        if not hasattr(self.scf, "colorize_adjoint"):
            raise NotImplementedError(
                "CovViaSparseCholesky.colorize_adjoint requires "
                "`SparseCholeskyFactor.colorize_adjoint`, which is not "
                "implemented yet. See the method docstring."
            )
        return self.scf.colorize_adjoint(y)

    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        """Solve Ax = b, with A, the current covariance matrix instance."""
        return self.scf.solve(b)

    def get_diagonal(self) -> NDArrayFloat:
        """
        Return the diagonal entries of the matrix (variances).
        The matrix is never built explicitly. Instead the matvec interface is
        used to multiply all column of the identity matrix.
        """
        return self.scf.get_diagonal()


class CovViaPrecisionCholesky(CovarianceMatrix):
    r"""
    Representation of a covariance via the Cholesky factorization of its inverse
    (aka the precision matrix).

    Notes
    -----
    Let the covariance matrix be :math:`A`, its precision matrix be
    :math:`P = A^{-1}`, and :math:`L` be the lower Cholesky factor such
    that :math:`L L^T = P`.
    Whitening of a data point :math:`x` is performed by computing
    :math:`x^T L`. :math:`\log\det{A}` is calculated as
    :math:`-2tr(\log{L})`, where the :math:`\log` operation is performed
    element-wise.

    This `Covariance` class does not support singular covariance matrices
    because the precision matrix does not exist for a singular covariance
    matrix.

    Examples
    --------
    Prepare a symmetric positive definite precision matrix ``P`` and a
    data point ``x``. (If the precision matrix is not already available,
    consider the other factory methods of the `Covariance` class.)

    >>> import numpy as np
    >>> import covmats
    >>> rng = np.random.default_rng()
    >>> n = 5
    >>> P = rng.random(size=(n, n))
    >>> P = P @ P.T  # a precision matrix must be positive definite
    >>> x = rng.random(size=n)

    Create the `Covariance` object.

    >>> cov = covmats.CovViaPrecisionCholesky(np.linalg.cholesky(P))

    Compare the functionality of the `Covariance` object against
    reference implementations.

    >>> res = cov.whiten(x)
    >>> ref = x @ np.linalg.cholesky(P)
    >>> np.allclose(res, ref)
    True
    >>> res = cov.log_pdet
    >>> ref = -np.linalg.slogdet(P)[-1]
    >>> np.allclose(res, ref)
    True

    """

    __slots__: List[str] = ["_L", "_precision", "_block_size"]

    def __init__(
        self, L: ArrayLike, precision: Optional[ArrayLike] = None, block_size: int = 256
    ) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        L : NDArrayFloat
            Lower triangle of the precision matrix Cholesky factorization.
        precision : Optional[NDArrayFloat], optional
            Dense precision matrix, by default None. If not provided, it is
            recomputed on demand as ``L @ L.T``.
        block_size : int, optional
            Number of columns of the identity matrix solved for at once in
            ``get_diagonal`` to avoid the memory consumption to blow. By default 256.
            See the memory note below.

        Raises
        ------
        ValueError
            If `L` is not a square, lower-triangular, two-dimensional array of
            real numbers.
        """
        self.L = np.asarray(L)
        super().__init__()
        if precision is not None:
            self._precision = self._validate_dense_matrix(precision, "precision")
        self._block_size = block_size

    @property
    def L(self) -> NDArrayFloat:
        """Lower triangle of the precision matrix Cholesky factorization."""
        return self._L

    @L.setter
    def L(self, L: NDArrayFloat) -> None:
        """Set the lower triangle of the precision matrix Cholesky factorization."""
        self._L = self._validate_dense_lower_triangle(
            self._validate_dense_matrix(L, "L"), "L"
        )
        # The dense matrix given at creation (if any) belongs to the previous factor
        self._precision: Optional[NDArrayFloat] = None
        self._log_pdet = -2 * np.log(np.diag(self.L)).sum(axis=-1)
        self.n_pts = np.shape(self.L)[0]
        self._subspace_size = self.n_pts
        self._rank = self.n_pts

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        return sp.linalg.cho_solve((self.L, True), x)

    def _todense(self) -> NDArrayFloat:
        return sp.linalg.cho_solve((self.L, True), np.eye(self.n_pts))

    @property
    def precision(self) -> NDArrayFloat:
        """
        Explicit dense representation of the precision matrix.
        """
        if self._precision is not None:
            return self._precision
        return self.L @ self.L.T

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a whitening transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to whiten with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        return x @ self.L

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        m = x.T.shape[0]
        res = sp.linalg.solve_triangular(self.L.T, x.T.reshape(m, -1), lower=False)
        # L1^T @ b.T = x.T
        return res.reshape(x.T.shape).T

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """
        Perform the adjoint of the colorizing transformation.

        ``colorize(x)`` solves ``L.T @ z = x``, i.e. ``colorize(x) = L^{-T}
        x``. Its adjoint is therefore ``(L^{-T})^T = L^{-1}``, obtained here
        by forward-solving ``L @ z = y`` (lower-triangular, unlike the
        backward solve used by ``colorize`` itself).
        """
        m = y.T.shape[0]
        res = sp.linalg.solve_triangular(self.L, y.T.reshape(m, -1), lower=True)
        return res.reshape(y.T.shape).T

    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        """Solve Ax = b, with A, the current covariance matrix instance."""
        if self._precision is not None:
            return self._precision @ b
        # Parentheses matter: O(n^2) instead of O(n^3) when forming L @ L.T first
        return self.L @ (self.L.T @ b)

    def get_diagonal(self) -> NDArrayFloat:
        r"""
        Return the diagonal entries of the matrix (variances).
        """
        diag = np.zeros(self.n_pts)
        for start in range(0, self.n_pts, self._block_size):
            stop = min(start + self._block_size, self.n_pts)
            I_block = np.zeros((self.n_pts, stop - start))
            I_block[start:stop, :] = np.eye(stop - start)
            Y_block = sp.linalg.solve_triangular(self.L, I_block, lower=True)
            diag[start:stop] = np.sum(Y_block**2, axis=0)
        return diag


class CovViaSparsePrecisionCholesky(CovarianceMatrix):
    r"""
    Representation of a covariance via the sparse Cholesky factorization of its
    sparse inverse (aka the precision matrix).

    Notes
    -----
    Let the covariance matrix be :math:`\mathbf{A}`, its precision matrix be
    :math:`\mathbf{Q} = \mathbf{A}^{-1}`, and let
    :math:`\mathbf{L}\mathbf{D}\mathbf{L}^{T} = \mathbf{P}\mathbf{Q}\mathbf{P}^{T}`
    be the sparse :math:`\mathbf{L}\mathbf{D}\mathbf{L}^{T}` factorization of
    :math:`\mathbf{Q}` (see :py:class:`SparseCholeskyFactor`).

    Products with the covariance matrix and whitening/colorizing operations
    are obtained by solving sparse triangular systems involving `L` and `D`,
    so that the dense covariance matrix :math:`\mathbf{A}` is never built
    explicitly. This makes this representation well suited to large-scale,
    sparse precision matrices such as those arising from Markov random fields
    or SPDE-based Gaussian random fields.

    This `Covariance` class does not support singular covariance/precision
    matrices because the Cholesky-like factorization does not exist for a
    singular matrix.

    Examples
    --------
    >>> import numpy as np
    >>> import scipy as sp
    >>> import covmats
    >>> Q = covmats.get_SPD_sparse_n11_example(seed=42)  # sparse precision
    >>> L, D, P = sp.linalg.ldl(Q.toarray())  # dense LDL' for the example
    >>> scf = covmats.SparseCholeskyFactor(
    ...     sp.sparse.csc_array(L), sp.sparse.csc_array(D), P
    ... )
    >>> cov = covmats.CovViaSparsePrecisionCholesky(scf)
    >>> x = np.random.default_rng(0).random(Q.shape[0])
    >>> np.allclose(cov.solve(cov @ x), x)
    True
    """

    __slots__: List[str] = [
        "_sparse_precision",
        "_scf",
    ]

    def __init__(
        self,
        scf: SparseCholeskyFactor,
        sparse_precision: Optional[sp.sparse.sparray] = None,
    ) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        scf : SparseCholeskyFactor
            Lower triangle of the sparse precision matrix Cholesky factorization.
        sparse_precision : Optional[sp.sparse.sparray], optional
            Sparse precision matrix (inverse of the covariance matrix), by default None
        """
        self.scf = scf

        if sparse_precision is not None:
            self._sparse_precision = self._validate_sparse_matrix(
                sparse_precision, "sparse_precision"
            )
        super().__init__()

    @property
    def scf(self) -> SparseCholeskyFactor:
        return self._scf

    @scf.setter
    def scf(self, scf: SparseCholeskyFactor) -> None:
        self._scf = scf
        # The matrix given at creation (if any) belongs to the previous factor
        self._sparse_precision: Optional[sp.sparse.sparray] = None
        self._n_pts = self._scf.L.shape[0]
        self._log_pdet = -self._scf.log_pdet
        self._subspace_size = self.n_pts
        self._rank = self._n_pts

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        return self.scf.solve(x)

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a whitening transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to whiten with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        return self.scf.whiten_inv(x)

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        return self.scf.colorize_inv(x)

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """
        Perform the adjoint of the colorizing transformation.

        See :py:meth:`SparseCholeskyFactor.colorize_inv_adjoint`, and
        :py:meth:`CovViaPrecisionCholesky._colorize_adjoint` for the dense
        equivalent.
        """
        return self.scf.colorize_inv_adjoint(y)

    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        """Return x = A^{-1} b."""
        if self._sparse_precision is not None:
            return self._sparse_precision.dot(b)
        # Two sparse products, `scf.mat` would form L @ D @ L.T at each call
        return self.scf @ b

    def get_diagonal(self) -> NDArrayFloat:
        """
        Return the diagonal entries of the matrix (variances).
        The matrix is never built explicitly. Instead the matvec interface is
        used to multiply all column of the identity matrix.
        """
        return self.scf.get_invdiagonal()

    def _todense(self):
        return self.scf.inv()

    @property
    def precision(self) -> sp.sparse.sparray:
        if self._sparse_precision is not None:
            return self._sparse_precision
        return self.scf.mat


class CovViaEigenFactorization(CovarianceMatrix):
    r"""
    Representation of a covariance provided via eigenfactorization

    Parameters
    ----------
    eigenfactorization : sequence
        A sequence (nominally a tuple) containing the eigenvalue and
        eigenvector arrays as computed by `scipy.sparse.eigsh`.

    Notes
    -----
    Let the covariance matrix be :math:`A`, let :math:`V` be matrix of
    eigenvectors, and let :math:`W` be the diagonal matrix of eigenvalues
    such that `V W V^T = A`.

    When all of the eigenvalues are strictly positive, whitening of a
    data point :math:`x` is performed by computing
    :math:`x^T (V W^{-1/2})`, where the inverse square root can be taken
    element-wise.
    :math:`\log\det{A}` is calculated as  :math:`tr(\log{W})`,
    where the :math:`\log` operation is performed element-wise.

    This `Covariance` class supports singular covariance matrices. When
    computing ``_log_pdet``, non-positive eigenvalues are ignored.
    Whitening is not well defined when the point to be whitened
    does not lie in the span of the columns of the covariance matrix. The
    convention taken here is to treat the inverse square root of
    non-positive eigenvalues as zeros.

    Examples
    --------
    Prepare a symmetric positive definite covariance matrix ``A`` and a
    data point ``x``.

    >>> import numpy as np
    >>> import covmats
    >>> rng = np.random.default_rng()
    >>> n = 5
    >>> A = rng.random(size=(n, n))
    >>> A = A @ A.T  # make the covariance symmetric positive definite
    >>> x = rng.random(size=n)

    Perform the eigenfactorization of ``A`` and create the `Covariance`
    object.

    >>> w, v = np.linalg.eigh(A)
    >>> cov = covmats.CovViaEigenFactorization((w, v))

    Compare the functionality of the `Covariance` object against
    reference implementations.

    >>> res = cov.whiten(x)
    >>> ref = x @ (v @ np.diag(w**-0.5))
    >>> np.allclose(res, ref)
    True
    >>> res = cov.log_pdet
    >>> ref = np.linalg.slogdet(A)[-1]
    >>> np.allclose(res, ref)
    True

    """

    __slots__: List[str] = ["_w", "_v", "_inv_w", "_sqrt_w", "_inv_sqrt_w"]

    def __init__(self, eigenfactorization: Tuple[NDArrayFloat, NDArrayFloat]) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        (eig_vals, eig_vects) : Tuple[NDArrayFloat, NDArrayFloat]
            - 1D vector of eigen values with size `n_pc`.
            - 2D arrays of eigen vectors (columns) with size `(Ns, n_pc)`. Ns being the
               number of elements in the original covariance matrix.

        """
        eigenvalues, eigenvectors = eigenfactorization
        # See if we do a common setter interface ?
        self.eig_vals = eigenvalues
        self.eig_vects = eigenvectors
        super().__init__()

    @property
    def n_pc(self) -> int:
        """
        Return the number of eigen vectors/values, i.e. principal components.

        It is determined from the eigen values vector size.
        """
        return self._w.size

    @property
    def subspace_size(self) -> int:
        return self.n_pc

    @property
    def eig_vals(self) -> NDArrayFloat:
        """Return the Eigen values."""
        return self._w

    @eig_vals.setter
    def eig_vals(self, value: NDArrayFloat) -> None:
        """Return the Eigen values."""
        self._w = np.reshape(np.asarray(value, dtype=np.float64), (-1, 1))
        # Singular matrices are supported: the (inverse) square roots and the inverse
        # of the non-positive eigenvalues are taken as zeros (pseudo-inverse).
        positive = self._w > 0.0
        self._sqrt_w = np.sqrt(np.where(positive, self._w, 0.0))
        self._inv_w = np.zeros_like(self._w)
        self._inv_w[positive] = 1.0 / self._w[positive]
        self._inv_sqrt_w = np.sqrt(self._inv_w)
        self._log_pdet = np.sum(np.log(self._w[positive])).item()
        self._subspace_size = np.size(self._w)
        self._rank = int(np.count_nonzero(positive))

    @property
    def eig_vects(self) -> NDArrayFloat:
        """Return the Eigen vectors."""
        return self._v

    @eig_vects.setter
    def eig_vects(self, value: NDArrayFloat) -> None:
        self._v = value
        self.n_pts = self._v.shape[0]

    def get_diagonal(self) -> NDArrayFloat:
        """
        Return the diagonal entries of the matrix (variances).
        """
        return np.square(self._v) @ self._w[:, 0]

    def _todense(self) -> NDArrayFloat:
        return np.dot(self._v, np.multiply(self._w, self._v.T))

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a whitening transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to whiten with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        return x @ (self._inv_sqrt_w * self._v.T).T

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        return x @ (self._sqrt_w * self._v.T)

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """
        Perform the adjoint of the colorizing transformation.

        ``colorize(x) = x @ (sqrt_w * v.T)``, i.e. ``V diag(sqrt_w) x`` for a
        single vector; its adjoint maps data space (dimension `n_pts`) back
        to white-noise space (dimension `subspace_size`) via
        ``diag(sqrt_w) @ V.T @ y``, computed here as
        ``(y @ v) * sqrt_w``.
        """
        return (y @ self._v) * self._sqrt_w.reshape(-1)

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        return np.dot(
            self._v,
            np.multiply(self._w, np.dot(self._v.T, x.reshape(-1, 1))),
        )

    def _matmat(self, X: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x."""
        assert np.shape(X)[0] == self.shape[0]
        return np.dot(
            self._v,
            np.multiply(self._w, np.dot(self._v.T, X)),
        )

    def solve(self, b: NDArrayFloat) -> NDArrayFloat:
        r"""
        Return $Q^{-1} b = ZD^{-1}Z^{T}b$.

        Parameters
        ----------
        b: NDArrayFloat
            Vector with shape ($N_{\mathrm{s}}$,) or ensemble matrix with
            shape ($N_{\mathrm{s}}$, $N_e$).

        Returns
        -------
        NDAarrayFloat
            Array with the same shape as `b`.
        """
        x = self._v @ (self._inv_w * (self._v.T @ np.reshape(b, (self.n_pts, -1))))
        return x.reshape(np.shape(b))

    def get_sparse_LLT_factor(self) -> csc_array:
        """
        Return the sparse factor L of the LL^T factorization of the eigen matrix.

        Return
        ------
        L: csc_array
            L = U * V^{T/2}.
        """
        # 1) Convert U sqrt(V) to a sparse format
        _coo = sp.sparse.coo_array(self._v * self._sqrt_w.T)
        # 2) Resize -> we now have a square matrix and indices are preserved
        #    (no intermediate lil format: it is slow to build and to resize)
        return sp.sparse.coo_array(
            (_coo.data, (_coo.row, _coo.col)), shape=self.shape
        ).tocsc()

    @property
    def precision(self) -> sp.sparse.sparray:
        return np.dot(
            self._v,
            np.multiply(self._inv_w, self._v.T),
        )


def get_eigen_factorization_gram_matrix_trick(
    anomalies: NDArrayFloat,
) -> Tuple[NDArrayFloat, NDArrayFloat]:
    r"""
    Eigen-factorize :math:`\mathbf{A}^{T}\mathbf{A}` using the Gram matrix trick.

    Rather than eigen-decomposing the (potentially large) :math:`N_s \times N_s`
    matrix :math:`\mathbf{A}^{T}\mathbf{A}` directly, this uses the fact that
    the non-zero eigenvalues of :math:`\mathbf{A}^{T}\mathbf{A}` and
    :math:`\mathbf{A}\mathbf{A}^{T}` are identical, and picks whichever of the
    two Gram matrices is smaller (:math:`N_e \times N_e` when there are fewer
    ensemble members than points). This is especially useful for
    :py:class:`CovViaEnsemble`, where :math:`N_e \ll N_s`.

    Parameters
    ----------
    anomalies : NDArrayFloat
        Matrix of anomalies with shape :math:`(N_e, N_s)`, :math:`N_e` being the
        number of ensemble members and :math:`N_s` the number of points.

    Returns
    -------
    Tuple[NDArrayFloat, NDArrayFloat]
        ``(V, s)``: `V`, the eigenvectors with shape :math:`(N_s, n_{pc})`, and
        `s`, the square roots of the associated (strictly positive) eigenvalues
        with shape :math:`(n_{pc},)`.
    """
    ne, n_pts = np.shape(anomalies)
    if ne < n_pts:
        GramM = anomalies @ anomalies.T  # ne x ne matrix
    else:
        GramM = anomalies.T @ anomalies  # n_pts x n_pts matrix

    # Computed eigen decomposition
    # Could be randomized for large matrices
    eigvals, U = sp.linalg.eigh(GramM)

    # Sort
    idx = eigvals.argsort()[::-1]
    eigvals = eigvals[idx]
    U = U[:, idx]

    # Keep only positive values(truncate)
    # The null space of centered anomalies (rank <= Ne - 1) shows up as eigenvalues of
    # the order of ``max(shape) * eps * max(eigvals)`` (up to ~0.5x in practice): the
    # tolerance must leave a margin, otherwise a spurious mode survives and
    # ``V = anomalies.T @ U / s`` divides noise by a (nearly) null singular value.
    tol = 10.0 * np.max(eigvals) * max(GramM.shape) * np.finfo(eigvals.dtype).eps
    mask = eigvals > tol

    eigvals = eigvals[mask]
    U = U[:, mask]

    # Rebuild the Eigen decomposition of anomalies
    s = np.sqrt(eigvals)

    if ne < n_pts:
        # U has shape (ne, n_pc)
        # anomalies has shape (ne, n_pts)
        V = (anomalies.T @ U) / s
    else:
        # U has shape (n_pts, p_pc)
        V = U
    # Vt has shape (n_pc, n_pts)
    return V, s


class CovViaEnsemble(CovarianceMatrix):
    r"""
    Represents a covariance matrix as an ensemble of realizations.

    For a given ensemble with shape (:math:`N_{s}`, :math:`N_{e}`), the number of
    points and the number of members in the ensemble respectively, the covariance
    matrix :math:`\mathbf{\Sigma_{ss}}` is approximated from the ensemble
    in the standard way of EnKF
    :cite:p:`evensenDataAssimilationEnsemble2007,aanonsenEnsembleKalmanFilter2009`:

    .. math::
        \mathbf{\Sigma_{ss}} = \frac{1}{N_{e} - 1} \sum_{j=1}^{N_{e}}\left(s_{j} -
        \overline{s}\right)\left(s_{j}
        - \overline{s^{l}} \right)^{T}

    Or by defining a matrix of anomalies
    :math:`\mathbf{A} = \mathbf{S} - \overline{\mathbf{S}}`
    with shape  (:math:`N_{s}`, :math:`N_{e}`):

    .. math::
        \mathbf{\Sigma_{ss}} = \frac{1}{N_{e} - 1} \mathbf{A}^{T}\mathbf{A}

    Note
    ----
    Practically, the dense covariance matrix is never built,
    only the anomalies matrix :math:`\mathbf{A}` is used. A low-rank eigen
    decomposition :math:`\mathbf{\Sigma_{ss}} = \mathbf{V}\mathbf{W}\mathbf{V}^{T}`
    is obtained from :math:`\mathbf{A}` using the Gram matrix trick (see
    :py:func:`get_eigen_factorization_gram_matrix_trick`), which is cheap when
    the ensemble size :math:`N_{e}` is much smaller than the number of points
    :math:`N_{s}`. The product between the inverse of the covariance matrix
    and a vector :math:`\mathbf{x} = \mathbf{\Sigma_{ss}}^{-1}\mathbf{b}` is
    then obtained as :math:`\mathbf{x} =
    \mathbf{V}\mathbf{W}^{-1}\mathbf{V}^{T}\mathbf{b}`.

    References
    ----------
    .. bibliography::
        :list: enumerated
        :filter: False

        evensenDataAssimilationEnsemble2007
        aanonsenEnsembleKalmanFilter2009

    """

    __slots__ = ["_ensemble", "_v", "_w", "_sqrt_w", "_inv_sqrt_w", "_inv_w"]

    def __init__(
        self,
        ensemble: NDArrayFloat,
    ) -> None:
        """
        Initiate the instance.

        Parameters
        ----------
        ensemble : NDArrayFloat
            Ensemble of realization with shape (:math:`N_{e}`, :math:`N_{s}`).
        """
        self.ensemble = ensemble
        super().__init__()

    @property
    def ensemble(self) -> NDArrayFloat:
        return self._ensemble

    @ensemble.setter
    def ensemble(self, value: NDArrayFloat) -> None:
        if np.ndim(value) != 2 or np.shape(value)[0] < 2:
            raise ValueError(
                "`ensemble` must have shape (n_ens, n_pts) with at least 2 members, "
                f"got shape {np.shape(value)}!"
            )
        self._ensemble = value
        # Drop values cached from a previous ensemble (they would be stale).
        self.__dict__.pop("anomalies", None)
        self.__dict__.pop("n_ens", None)

        # build preconditioner using Eigen decomposition
        self._v, self._sqrt_w = get_eigen_factorization_gram_matrix_trick(
            self.anomalies / np.sqrt((self.n_ens - 1))
        )
        self._w = self._sqrt_w**2
        self._inv_w = 1.0 / self._w
        self._inv_sqrt_w = 1.0 / (self._sqrt_w)

        self.n_pts = np.shape(self.ensemble)[1]
        self._subspace_size = np.shape(self._v)[1]
        # Same convention as `CovViaEigenFactorization`: the pseudo-determinant
        # only involves the strictly positive eigenvalues.
        self._rank = self._subspace_size
        self._log_pdet = float(np.sum(np.log(self._w)))

    @cached_property
    def anomalies(self) -> NDArrayFloat:
        """
        Return the matrix of anomalies.

        """
        return self.ensemble - np.mean(self.ensemble, axis=0, keepdims=True)

    @cached_property
    def n_ens(self) -> int:
        """Return the number of members in the ensemble."""
        return self.ensemble.shape[0]

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix times the vector x (dot product)."""
        return np.linalg.multi_dot([self.anomalies.T, self.anomalies, x]) / (
            self.n_ens - 1
        )

    def _whiten(self, x: NDArrayFloat) -> NDArrayFloat:
        """
        Perform a whitening transformation on data.

        Parameters
        ----------
        x : NDArrayFloat
            Data to whiten with shape (..., n), n being the number of points covered
            by the covariance matrix.

        Returns
        -------
        NDArrayFloat
            Transformed data with shape (..., n)
        """
        return x @ (self._v * self._inv_sqrt_w[None, :])

    def _colorize(self, x: NDArrayFloat) -> NDArrayFloat:
        return x @ (self._sqrt_w[None, :].T * self._v.T)

    def _colorize_adjoint(self, y: NDArrayFloat) -> NDArrayFloat:
        """
        Perform the adjoint of the colorizing transformation.

        ``colorize(x) = x @ (sqrt_w[None, :].T * v.T)``, i.e. ``V diag(sqrt_w)
        x`` for a single vector; its adjoint maps data space (dimension
        `n_pts`) back to the low-rank white-noise space (dimension
        `subspace_size`) via ``diag(sqrt_w) @ V.T @ y``, computed here as
        ``(y @ v) * sqrt_w``.
        """
        return (y @ self._v) * self._sqrt_w

    def _todense(self) -> NDArrayFloat:
        """
        Return a dense representation of the matrix.
        """
        return self.anomalies.T @ self.anomalies / (self.n_ens - 1)

    def solve(
        self, b: NDArrayFloat, rtol: float = 1e-12, maxiter: int = 1000
    ) -> NDArrayFloat:
        r"""
        Return :math:`\mathbf{\Sigma_{ss}}^{-1}\mathbf{b}`.

        Note that the dense covariance matrix is never built explicitly.
        Instead, the low-rank eigen decomposition
        :math:`\mathbf{\Sigma_{ss}} = \mathbf{V}\mathbf{W}\mathbf{V}^{T}`
        obtained via the Gram matrix trick (see
        :py:func:`get_eigen_factorization_gram_matrix_trick`) is used, so that
        :math:`\mathbf{\Sigma_{ss}}^{-1}\mathbf{b} =
        \mathbf{V}\mathbf{W}^{-1}\mathbf{V}^{T}\mathbf{b}`.

        Parameters
        ----------
        b : NDArrayFloat
            Column vector with shape (n,) or ensemble matrix with shape (n, ne).
        rtol : float, optional
            Unused, kept for interface consistency with other representations.
        maxiter : int, optional
            Unused, kept for interface consistency with other representations.

        Returns
        -------
        NDArrayFloat
            :math:`\mathbf{x}` with the same shape as `b`.
        """
        return np.linalg.multi_dot(
            [
                (self._v * self._inv_w[None, :]),
                self._v.T,
                b,
            ]
        )

    def get_diagonal(self) -> NDArrayFloat:
        """Return the diagonal entries of the matrix (variances)."""
        return np.sum((self.anomalies**2), axis=0) / (self.n_ens - 1.0)

    @property
    def precision(self) -> NDArrayFloat:
        return (self._v * self._inv_w[None, :]) @ self._v.T


def _scale_points(
    pts: NDArrayFloat, len_scale: Union[float, NDArrayFloat]
) -> NDArrayFloat:
    """Divide the coordinates (Npts, Ndim) by a scalar or per-dimension length."""
    pts = np.asarray(pts, dtype=np.float64)
    ls = np.broadcast_to(np.asarray(len_scale, dtype=np.float64), (pts.shape[1],))
    return pts / ls[None, :]


def _generate_dense_matrix_from_kernel(
    pts: NDArrayFloat, kernel: Callable, len_scale: Union[float, NDArrayFloat]
) -> NDArrayFloat:
    """
    Generate the dense kernel matrix :math:`K_{ij} = k(\\lVert x_i - x_j \\rVert)`.

    The nugget is *not* included, see :py:class:`CovKernelAsLinop`.

    Compute O(dim^2) interactions.

    Parameters
    ----------
    pts : NDArrayFloat
        Coordinates of the points covered by the covariance matrix, with shape
        (Npts, Ndim), Ndim being the number of spatial dimensions.
    kernel : Callable
        Covariance kernel. It must accept an array of (scaled) distances and
        return the associated covariance values.
    len_scale: Union[float, NDArrayFloat]
        Correlation length(s) used to scale the points coordinates before
        evaluating the kernel. Either a scalar (isotropic) or a vector with
        one length per dimension (anisotropic).

    Returns
    -------
    NDArrayFloat
        The dense kernel matrix.
    """
    scaled_pts = _scale_points(pts, len_scale)
    return kernel(sp.spatial.distance.cdist(scaled_pts, scaled_pts))


class CovKernelAsLinop(_PickleSafeLinearOperator, abc.ABC):
    """
    Abstract class providing linear operator capability from a kernel definition.

    Given a covariance kernel and a set of points, this builds a
    :py:class:`~scipy.sparse.linalg.LinearOperator` exposing matrix-vector
    products with the corresponding (Npts, Npts) covariance matrix, without
    requiring the user to assemble it densely themselves. It only provides
    linear-operator capabilities (matrix-vector products and, via GMRES,
    linear solves) -- no sampling or other statistical calculations, unlike
    the full :py:class:`CovarianceMatrix` hierarchy.

    The operator represents

    .. math::

        \\mathbf{C} = \\mathbf{K} + \\tau^2 \\mathbf{I}, \\quad
        K_{ij} = k\\left(\\left\\lVert
        \\frac{x_i - x_j}{\\ell} \\right\\rVert\\right),

    where :math:`k` is the kernel, :math:`\\ell` the (possibly per-dimension) length
    scale and :math:`\\tau^2` =  `nugget` the nugget effect: an *absolute* variance
    (same units as the kernel values) added to the diagonal. It must be
    non-negative, which guarantees that :math:`\\mathbf{C}` is at least as well
    conditioned as :math:`\\mathbf{K}`: :math:`\\lambda_{\\min}(\\mathbf{C}) \\geq
    \\tau^2`. It is applied once, in this class, so that all the operations
    (matrix-vector product, dense matrix, diagonal, solve, preconditioner) are
    consistent.

    Notes
    -----
    To implement a new type of matrix (e.g. another fast matrix-vector product), only
    override :py:meth:`CovKernelAsLinop._kernel_matvec`, which must return
    :math:`\\mathbf{K}\\mathbf{x}` **without** the nugget. Do not handle the nugget in
    the subclass.

    See Also
    --------
    CovKernelAsLinopViaFFT : A subclass specialized for stationary kernels on
        regular grids, using FFT-based matrix-vector products that avoid
        building the dense matrix even once.
    """

    __slots__: List[str] = [
        "_kernel",
        "_pts",
        "_nugget",
        "_len_scale",
        "_preconditioner",
        "_preconditioner_type",
        "count",
        "dtype",
        "solvematvecs",
    ]

    def __init__(
        self,
        pts: NDArrayFloat,
        kernel: Callable,
        len_scale: Union[float, NDArrayFloat],
        nugget: float = 0.0,
        k: Optional[int] = None,
        is_use_preconditioner: bool = False,
        preconditioner: str = "vecchia",
    ) -> None:
        r"""
        Initialize the instance.

        Parameters
        ----------
        pts : NDArrayFloat
            Coordinates of the points covered by the covariance matrix, with
            shape (Npts, Ndim), Ndim being the number of spatial dimensions.
        kernel : Callable
            Covariance kernel. It must accept an array of (scaled) distances
            and return the associated covariance values, e.g. an exponential
            or Matérn kernel.
        len_scale : Union[float, NDArrayFloat]
            Correlation length(s) used to scale the points coordinates before
            evaluating the kernel. Either a scalar (isotropic) or a vector
            with one length per dimension (anisotropic).
        nugget : float, optional
            Nugget effect :math:`\tau^2 \geq 0`: an absolute variance (same units as
            the kernel) added to the diagonal of the covariance matrix,
            :math:`\mathbf{C} = \mathbf{K} + \tau^2 \mathbf{I}`. It improves the
            conditioning. By default 0.0 (no nugget).
        k : Optional[int], optional
            Number of neighbors used to build the preconditioner when
            `is_use_preconditioner` is True. Larger values are more expensive but
            result in fewer iterations. By default 30 for "vecchia" and 100 for
            "local" (or the number of points if it is lower).
        is_use_preconditioner : bool, optional
            Whether to build a sparse preconditioner at instance creation and
            use it when solving :math:`\mathbf{Ax} = \mathbf{b}` systems with
            :py:meth:`CovKernelAsLinop.solve`. By default False.
        preconditioner : {"vecchia", "local"}, optional
            Type of preconditioner. "vecchia" (default) is a symmetric positive definite
            approximation of the inverse, used with the conjugate gradient. "local" is
            the former one: cheaper to build, but not symmetric. It is used
            with GMRES, and needs far more iterations or may even not converge,
            especially with smooth kernels.
        """
        nugget = float(nugget)
        if not np.isfinite(nugget) or nugget < 0.0:
            raise ValueError(
                f"`nugget` is a variance: it must be finite and >= 0 (got {nugget})!"
            )
        pts = np.asarray(pts)
        if pts.ndim != 2:
            raise ValueError(f"`pts` must have shape (Npts, Ndim), got {pts.shape}!")
        self._kernel: Callable = kernel
        self._pts: NDArrayFloat = pts
        self._nugget: float = nugget
        self._len_scale: Union[float, NDArrayFloat] = len_scale
        # counters
        self.count: int = 0
        self.solvematvecs: int = 0

        super().__init__(shape=(self.n_pts, self.n_pts), dtype="d")
        self.dtype = np.dtype("d")  # float64 for LinearOperator

        if preconditioner not in ("vecchia", "local"):
            raise ValueError(
                "`preconditioner` must be 'vecchia' or 'local', "
                f"got {preconditioner!r}!"
            )
        self._preconditioner_type: str = preconditioner
        # "local": approximate inverse, "vecchia": factor G of it (G^T G)
        self._preconditioner: Optional[csr_array] = None
        if is_use_preconditioner:
            is_vecchia = preconditioner == "vecchia"
            if k is None:
                k = min(30 if is_vecchia else 100, self.n_pts)
            build = (
                _build_vecchia_preconditioner
                if is_vecchia
                else _build_kernel_preconditioner
            )
            # The kernel expects scaled distances, as in `todense`/FFT matvec.
            self._preconditioner = build(
                _scale_points(pts, len_scale), kernel, k=k, nugget=nugget
            )

    @property
    def n_pts(self) -> int:
        """Return the number of points covered."""
        return np.shape(self._pts)[0]

    @property
    def shape(self) -> Tuple[int, int]:
        """Shape of the covariance matrix (n, n)."""
        return (self.n_pts, self.n_pts)

    @shape.setter
    def shape(self, value: Tuple[int, int]) -> None:
        """Shape of the covariance matrix (n, n)."""
        pass

    @property
    def nugget(self) -> float:
        """Return the nugget effect (variance added to the diagonal)."""
        return self._nugget

    def _kernel_todense(self) -> NDArrayFloat:
        """Return the dense kernel matrix K, without the nugget."""
        return _generate_dense_matrix_from_kernel(
            self._pts, self._kernel, self._len_scale
        )

    def todense(self) -> NDArrayFloat:
        r"""
        Explicit dense representation of the covariance matrix.

        It is :math:`\mathbf{C} = \mathbf{K} + \tau^2 \mathbf{I}`.
        """
        C = self._kernel_todense()
        if self._nugget != 0.0:
            C[np.diag_indices_from(C)] += self._nugget
        return C

    @cached_property
    def _dense_kernel_matrix(self) -> NDArrayFloat:
        """
        Cache the dense (Npts, Npts) kernel matrix K (without nugget).

        Note
        ----
        This makes the default :py:meth:`CovKernelAsLinop._kernel_matvec` (and hence
        :py:meth:`CovKernelAsLinop.solve`, which calls it repeatedly through
        GMRES) efficient after the first call, at the cost of the O(Npts^2)
        memory of the dense representation. For very large point sets where
        this is prohibitive, and when the kernel is stationary on a regular
        grid, prefer :py:class:`CovKernelAsLinopViaFFT`, which never
        materializes the dense matrix.
        """
        return self._kernel_todense()

    def _kernel_matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        r"""
        Return :math:`\mathbf{K}\mathbf{x}`, **without** the nugget.

        This is the only method to override to provide a new type of matrix
        (the nugget, counters, diagonal, solve and preconditioner are handled here).
        """
        return self._dense_kernel_matrix @ x

    def _matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix :math:`(K + \\tau^2 I)` times the vector x."""
        self.count += 1
        y = np.reshape(self._kernel_matvec(x), np.shape(x))
        if self._nugget != 0.0:
            y = y + self._nugget * x
        return y

    def _kernel_matmat(self, X: NDArrayFloat) -> NDArrayFloat:
        r"""
        Return :math:`\mathbf{K}\mathbf{X}` with X (n, m), **without** the nugget.

        By default, :py:meth:`CovKernelAsLinop._kernel_matvec` is applied to each
        column. Overriding it is optional, and only useful if several vectors can be
        multiplied faster at once.
        """
        if type(self)._kernel_matvec is CovKernelAsLinop._kernel_matvec:
            return self._dense_kernel_matrix @ X
        out = np.empty((self.n_pts, X.shape[1]))
        for j in range(X.shape[1]):
            out[:, j] = np.ravel(self._kernel_matvec(X[:, j]))
        return out

    def _matmat(self, X: NDArrayFloat) -> NDArrayFloat:
        """Return the covariance matrix :math:`(K + \\tau^2 I)` times the matrix X."""
        self.count += X.shape[1]
        Y = self._kernel_matmat(X)
        if self._nugget != 0.0:
            Y = Y + self._nugget * X
        return Y

    def _rmatvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return A.T @ x (A is symmetric)."""
        return self._matvec(x)

    def _rmatmat(self, X: NDArrayFloat) -> NDArrayFloat:
        """Return A.T @ X (A is symmetric)."""
        return self._matmat(X)

    def get_diagonal(self) -> NDArrayFloat:
        """Return the diagonal entries of the matrix (variances + nugget)."""
        return self._kernel(np.zeros(self.n_pts)) + self._nugget

    def get_trace(self) -> float:
        """Return the trace of the covariance matrix (sum of diagonal elements)."""
        return np.sum(self.get_diagonal()).item()

    def reset_comptors(self) -> None:
        """Reset the internal call counters (`count` and `solvematvecs`) to zero."""
        self.count = 0
        self.solvematvecs = 0

    def itercount(self) -> int:
        """Return the cumulated number of CG/GMRES iterations performed by `solve`."""
        return self.solvematvecs

    def solve(
        self,
        b: NDArrayFloat,
        rtol: float = 1e-12,
        maxiter: int = 1000,
        solver: str = "auto",
    ) -> NDArrayFloat:
        """
        Solve Ax = b, with A, the current covariance matrix instance.

        Notes
        -----
        It only relies on matrix-vector multiplications (column by column). The matrix
        being symmetric positive definite, the conjugate gradient (CG) is the method
        of choice: it does not stagnate, unlike GMRES which is restarted every 20
        iterations. However, CG requires a symmetric preconditioner, which is not the
        case of the "local" one: GMRES is used with it.

        Parameters
        ----------
        b : NDArrayFloat
            Array with shape (n,), (n, 1) or (n, ne), ne being the number of
            vectors (columns). `x` will have the same shape as b.
        rtol : float, optional
            Relative tolerance on the residual norm, by default 1e-12
        maxiter : int, optional
            Maximum number of iterations, by default 1000
        solver : {"auto", "cg", "gmres"}, optional
            Iterative method. "auto" (default) selects "gmres" if the instance has a
            "local" preconditioner and "cg" otherwise. "cg" ignores the "local"
            preconditioner.

        Returns
        -------
        NDArrayFloat
            The x array with same shape as b.

        """
        if solver not in ("auto", "cg", "gmres"):
            raise ValueError(
                f"`solver` must be 'auto', 'cg' or 'gmres', got {solver!r}!"
            )
        M: Optional[Union[csr_array, LinearOperator]] = self._preconditioner
        if M is not None and self._preconditioner_type == "vecchia":
            G, Gt = M, csr_array(M.T)
            M = LinearOperator(
                shape=self.shape,
                matvec=lambda r: Gt @ (G @ r),  # ty: ignore[unknown-argument]
                dtype=np.float64,
            )
        elif M is not None:
            if solver == "auto":
                solver = "gmres"
            if solver == "cg":
                M = None  # not symmetric
        if solver == "auto":
            solver = "cg"

        # make sure to have a 2d float array (an integer `b` would truncate `x`)
        _b = np.reshape(np.asarray(b, dtype=np.float64), (self.n_pts, -1))

        nv = np.shape(_b)[1]
        x = np.zeros_like(_b)

        # CG and GMRES only handle one right-hand side at a time
        for i in range(nv):
            # fresh counter per right-hand side, otherwise the iterations of the
            # previous columns are counted again (quadratic over-counting).
            residual = CallBack()
            if solver == "cg":
                x[:, i], info = cg(
                    self,
                    b=_b[:, i],
                    rtol=rtol,
                    maxiter=maxiter,
                    callback=residual,
                    M=M,
                    atol=0.0,
                )
            else:
                x[:, i], info = gmres(
                    self,
                    b=_b[:, i],
                    rtol=rtol,
                    maxiter=maxiter,
                    callback=residual,
                    callback_type="legacy",
                    M=M,
                    atol=0.0,
                )
            self.solvematvecs += residual.itercount
            if info != 0:
                warnings.warn(
                    f"{solver.upper()} did not converge for column {i} (info={info}).",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # Get the original shape back
        return x.reshape(np.shape(b))


def _build_kernel_preconditioner(
    pts: NDArrayFloat,
    kernel: Callable,
    k: int = 100,
    logger: Optional[logging.Logger] = None,
    nugget: float = 0.0,
) -> csr_array:
    """
    Implementation of the preconditioner based on changing basis.

    Parameters
    ----------
    pts : NDArrayFloat
        The points (n, m) with n the number of data points and m the dimension of
        coordinates.
    kernel: Callable
        The covariance kernel defined as a callable instance.
    k : int, optional
        Number of local centers in the preconditioner. Controls the sparity of
        the preconditioner. By default 100.
    logger : Optional[logging.Logger], optional
        Logger used to report the elapsed time. By default None.
    nugget : float, optional
        Variance added to the diagonal of the local covariance matrices, so that
        the preconditioner approximates the inverse of :math:`K + \\tau^2 I`.
        By default 0.0.

    Returns
    -------
    csr_array
        Sparse approximate inverse (precision) matrix with shape (n, n), used
        as a preconditioner `M` for the GMRES solve in
        :py:meth:`CovKernelAsLinop.solve`.

    Raises
    ------
    ValueError
        If the number of points is null, or if `k` is greater than the number
        of points.

    Notes:
    ------
    Implementation of the preconditioner based on local centers.
    The parameter k controls the sparsity and the effectiveness of the preconditioner.
    Larger k is more expensive but results in fewer iterations.
    For large ill-conditioned systems, it is best to use a nugget effect to make the
    problem better conditioned.
    To Do: implementation based on local centers and additional points.

    """
    nb_pts: int = pts.shape[0]
    if nb_pts <= 0:
        raise ValueError("The number of points cannot be null !")
    if nb_pts < k:
        raise ValueError(
            f"k ({k}) must be lower or equal to the number of points ({nb_pts})!"
        )

    # Build the tree
    start: float = time()
    tree: sp.spatial.cKDTree = sp.spatial.cKDTree(pts, leafsize=32)
    end: float = time()

    if logger is not None:
        logger.info(f"Tree building time = {end - start}")

    # Find the nearest neighbors of all the points
    start = time()
    _dist, ind = tree.query(pts, k=k)
    ind = np.reshape(ind, (nb_pts, k))  # scipy drops the last axis for k = 1
    # The i-th row must start with the point i itself. It is not guaranteed when several
    # points share the same coordinates (null distances are returned in any order, and
    # i may even be missing if there are more than k duplicates).
    is_self = ind == np.arange(nb_pts)[:, None]
    pos = np.where(is_self.any(axis=1), is_self.argmax(axis=1), 0)
    ind[np.arange(nb_pts), pos] = ind[:, 0]
    ind[:, 0] = np.arange(nb_pts)
    end = time()

    if logger is not None:
        logger.info(f"Nearest neighbor computation time = {end - start}")

    n_singular: int = 0
    y = np.zeros(k, dtype="d")
    y[0] = 1.0

    row = np.tile(np.arange(nb_pts), (k, 1)).transpose()
    col = np.copy(ind)
    nu = np.zeros((nb_pts, k), dtype="d")

    start = time()
    potrf, potrs = sp.linalg.lapack.get_lapack_funcs(
        ("potrf", "potrs"), (np.empty((k, k), dtype="d"),)
    )
    for i in np.arange(nb_pts):
        Q = kernel(cdist(pts[ind[i, :], :], pts[ind[i, :], :]))
        if nugget != 0.0:
            Q[np.diag_indices(k)] += nugget
        diag0 = Q[0, 0]
        c, info = potrf(Q, lower=True, overwrite_a=True, clean=False)
        if info == 0:
            nu[i], info = potrs(c, y, lower=True)
        if info != 0:
            # Singular local matrix: fall back to the Jacobi preconditioner
            nu[i] = y / diag0
            n_singular += 1

    if n_singular != 0:
        warnings.warn(
            f"{n_singular} of the {nb_pts} local covariance matrices are not "
            "numerically positive definite (duplicated points or very smooth kernel): "
            "the preconditioner is degraded. Use a (larger) nugget.",
            RuntimeWarning,
            stacklevel=3,
        )

    end = time()

    if logger is not None:
        logger.info("Elapsed time = %g" % (end - start))

    ij = np.zeros((nb_pts * k, 2), dtype="i")
    ij[:, 0] = np.copy(np.reshape(row, nb_pts * k, order="F").transpose())
    ij[:, 1] = np.copy(np.reshape(col, nb_pts * k, order="F").transpose())

    data = np.copy(np.reshape(nu, nb_pts * k, order="F").transpose())
    return csr_array((data, ij.transpose()), shape=(nb_pts, nb_pts), dtype="d")


def _find_previous_neighbors(pts: NDArrayFloat, k: int) -> NDArrayInt:
    """
    Return the k nearest neighbors of each point **among the ones that precede it**.

    Parameters
    ----------
    pts : NDArrayFloat
        Coordinates with shape (n, d), in random order.
    k : int
        Number of neighbors.

    Returns
    -------
    NDArrayInt
        Indices with shape (n - k, k), for the points k to n - 1. The points 0 to k - 1
        do not have enough predecessors.
    """
    n = pts.shape[0]
    out = np.empty((n - k, k), dtype=np.int64)
    if k == 0:
        return out
    start = k
    while start < n:
        # At least half of the points of the tree precede any point of [start, stop)
        stop = min(n, 2 * start)
        tree = sp.spatial.cKDTree(pts[:stop])
        for first in range(start, stop, 2**14):
            todo = np.arange(first, min(first + 2**14, stop))
            m = min(3 * k + 1, stop)
            while todo.size != 0:
                _, ind = tree.query(pts[todo], k=m)
                ind = np.reshape(ind, (todo.size, m))
                is_previous = ind < todo[:, None]
                found = np.count_nonzero(is_previous, axis=1) >= k
                # Stable sort: the previous points first, by increasing distance
                rank = np.argsort(~is_previous[found], axis=1, kind="stable")[:, :k]
                out[todo[found] - k] = np.take_along_axis(ind[found], rank, axis=1)
                todo = todo[~found]
                m = min(2 * m, stop)
        start = stop
    return out


def _last_rows_of_inverse_cholesky(C: NDArrayFloat) -> Tuple[NDArrayFloat, int]:
    r"""
    Return the last row of :math:`L^{-1}` with :math:`C = L L^T`, for each matrix.

    Parameters
    ----------
    C : NDArrayFloat
        Covariance matrices with shape (b, m, m).

    Returns
    -------
    Tuple[NDArrayFloat, int]
        The rows, with shape (b, m), and the number of matrices which are not positive
        definite, even with a small shift, and for which only the variance was used.
    """
    n_failed = 0
    m = C.shape[1]
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        # At least one is numerically singular (duplicated points, smooth kernel...):
        # shift its diagonal as little as possible.
        L = np.zeros_like(C)
        for b in range(C.shape[0]):
            scale = np.max(np.diag(C[b]))
            for shift in (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6):
                try:
                    L[b] = np.linalg.cholesky(C[b] + shift * scale * np.eye(m))
                    break
                except np.linalg.LinAlgError:
                    continue
            else:
                L[b] = np.diag(np.sqrt(np.abs(np.diag(C[b]))))
                n_failed += 1
    rhs = np.zeros((C.shape[0], m, 1))
    rhs[:, -1] = 1.0
    return np.linalg.solve(L.transpose(0, 2, 1), rhs)[:, :, 0], n_failed


def _build_vecchia_preconditioner(
    pts: NDArrayFloat, kernel: Callable, k: int = 100, nugget: float = 0.0
) -> csr_array:
    r"""
    Return the sparse factor :math:`G` of the Vecchia approximation of the precision.

    The points being sorted, each one is only conditioned on its `k - 1` nearest
    predecessors :cite:p:`vecchiaEstimationModelIdentification1988`, instead of all of
    them. It gives :math:`\mathbf{C}^{-1} \approx \mathbf{G}^T \mathbf{G}`, which is
    symmetric positive definite by construction, and hence suitable for the conjugate
    gradient, contrary to :py:func:`_build_kernel_preconditioner`.

    Parameters
    ----------
    pts : NDArrayFloat
        Coordinates of the points (scaled by the correlation lengths), shape (n, d).
    kernel : Callable
        Covariance kernel.
    k : int, optional
        Number of entries per row of :math:`G`, by default 100.
    nugget : float, optional
        Variance added to the diagonal, by default 0.0.

    Returns
    -------
    csr_array
        Sparse matrix :math:`G` with shape (n, n).
    """
    n, d = pts.shape
    if n < k:
        raise ValueError(
            f"k ({k}) must be lower or equal to the number of points ({n})!"
        )
    # With a random order, the predecessors of a point are spread over the domain, which
    # is far better than the natural order. The seed is fixed for reproducibility.
    order = np.random.default_rng(0).permutation(n)
    pts = pts[order]
    neighbors = _find_previous_neighbors(pts, k - 1)

    def get_rows(ind: NDArrayInt) -> Tuple[NDArrayFloat, int]:
        x = pts[ind]
        diff = x[:, :, None, :] - x[:, None, :, :]
        dist = np.sqrt(np.einsum("bijd,bijd->bij", diff, diff))
        m = ind.shape[1]
        C = np.reshape(kernel(dist.reshape(-1, m)), dist.shape).astype(np.float64)
        C[:, np.arange(m), np.arange(m)] += nugget
        return _last_rows_of_inverse_cholesky(C)

    # The last index of each row is the point itself
    batches = [np.arange(i + 1)[None, :] for i in range(k - 1)]
    all_rows = np.hstack([neighbors, np.arange(k - 1, n)[:, None]])
    size = max(1, 2**21 // (k * k * d))
    batches += [all_rows[i : i + size] for i in range(0, all_rows.shape[0], size)]  # ty: ignore[unsupported-operator]

    data, n_failed = [], 0
    for ind in batches:
        values, failed = get_rows(ind)
        data.append(values.ravel())
        n_failed += failed
    if n_failed != 0:
        warnings.warn(
            f"{n_failed} of the {n} local covariance matrices are not positive "
            "definite: the preconditioner is degraded. Check the kernel.",
            RuntimeWarning,
            stacklevel=3,
        )
    lengths = np.minimum(np.arange(1, n + 1), k)
    indptr = np.concatenate([[0], np.cumsum(lengths)])
    # Back to the original numbering of the points (the order of the rows is irrelevant)
    indices = order[np.concatenate([ind.ravel() for ind in batches])]
    G = csr_array((np.concatenate(data), indices, indptr), shape=(n, n))
    G.sort_indices()
    return G


class CovKernelAsLinopViaFFT(CovKernelAsLinop):
    """
    Represents a fast fourier transform covariance matrix.

    FFT based operations if kernel is stationary or translation invariant and points
    are on a regular grid.

    Notes
    -----
    This FFT-based code is a reimplementation of Arvind Saibaba's work
    (https://github.com/arvindks/kle).

    TODO: add references.
    """

    __slots__: List[str] = ["_first_row", "_spectrum"]

    def __init__(
        self,
        kernel,
        mesh_dim: Union[float, NDArrayFloat, Sequence[float]],
        domain_shape: Union[int, NDArrayInt, Sequence[int]],
        len_scale: Union[float, NDArrayFloat],
        nugget: float = 0.0,
        k: Optional[int] = None,
        is_use_preconditioner: bool = False,
        preconditioner: str = "vecchia",
    ) -> None:
        """
        Initialize the instance.

        Parameters
        ----------
        kernel : Callable
            Covariance kernel. It must accept an array of (scaled) distances
            and return the associated covariance values, e.g. an exponential
            or Matérn kernel.
        mesh_dim : Union[float, NDArrayFloat, Sequence[float]]
            Dimensions of one mesh (grid cell) of the regular grid, one value
            per spatial dimension.
        domain_shape : Union[int, NDArrayInt, Sequence[int]]
            Shape of the regular grid (number of grid cells along each axis).
            Supports 1D, 2D and 3D grids.
        len_scale : Union[float, NDArrayFloat]
            Correlation length(s) used to scale the points coordinates before
            evaluating the kernel. Either a scalar (isotropic) or a vector
            with one length per dimension (anisotropic).
        nugget : float, optional
            Nugget effect :math:`\\tau^2 \\geq 0`: an absolute variance (same units as
            the kernel) added to the diagonal of the covariance matrix,
            :math:`\\mathbf{C} = \\mathbf{K} + \\tau^2 \\mathbf{I}`. It improves the
            conditioning. By default 0.0 (no nugget).
        k : Optional[int], optional
            Number of neighbors used to build the preconditioner. It must not exceed the
            number of points. By default 30 for "vecchia" and 100 for "local" (or the
            number of points if it is lower).
        is_use_preconditioner: bool
            Whether to build the preconditioner at instance creation and use it to
            solve Ax = b systems. The default is False.
        preconditioner : {"vecchia", "local"}, optional
            Type of preconditioner. "vecchia" (default) is a symmetric positive definite
            approximation of the inverse, used with the conjugate gradient. "local" is
            the former one: cheaper to build, but not symmetric. It is used
            with GMRES, and needs far more iterations or may even not converge,
            especially with smooth kernels.
        """
        self.param_shape: NDArrayInt = np.array(domain_shape, dtype=np.int64)
        # Coordinates of the points in the grid with shape (Npts, Ndim)
        pts = get_pts_coords_regular_grid(mesh_dim, self.param_shape)

        self._first_row = create_toepliz_first_row(pts, kernel, len_scale)
        # The FFT of the circulant embedding is the same for every product: do it once
        self._spectrum = toeplitz_circulant_spectrum(self._first_row, self.param_shape)
        super().__init__(
            pts,
            kernel,
            len_scale=len_scale,
            nugget=nugget,
            k=k,
            is_use_preconditioner=is_use_preconditioner,
            preconditioner=preconditioner,
        )

    def _kernel_matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return K times the vector x (without nugget), using FFTs."""
        return toeplitz_product_from_spectrum(x, self._spectrum, self.param_shape)


def get_linop_eigen_factorization(
    linop: LinearOperator,
    size: int,
    n_pc: int,
    random_state: Optional[Union[int, RandomState, Generator]] = None,
) -> Tuple[NDArrayFloat, NDArrayFloat]:
    """
    Compute Eigenmodes of the covariance.

    Parameters
    ----------
    linop: LinearOperator
        The covariance matrix as a linear operator to factorize.
    size: int
        Input vector size for the linear operator.
    n_pc : int
        Number of principal component in the matrix.
    random_state: Optional[Union[int, np.random.Generator, np.random.RandomState]]
        Pseudorandom number generator state used to generate resamples.
        If `random_state` is ``None`` (or `np.random`), the
        `numpy.random.RandomState` singleton is used.
        If `random_state` is an int, a new ``RandomState`` instance is used,
        seeded with `random_state`.
        If `random_state` is already a ``Generator`` or ``RandomState``
        instance then that instance is used.

    Raises
    ------
    NotImplementedError
        If a method difference from arpack is used for decomposition.

    Returns
    -------
    Tuple[NDArrayFloat, NDArrayFloat]
        Eigen values and eigen vectors.
    """
    logger.info("Eigen factorization of linear operator")

    # twopass = False if not 'twopass' in self.params else self.params['twopass']
    start = time()

    # Random state for v0 vector used by eigsh and svds
    if random_state is not None:
        random_state = check_random_state(random_state)
        v0 = random_state.uniform(size=(size,))
    else:
        v0 = None

    eig_vals, eig_vects = sp.sparse.linalg.eigsh(linop, k=n_pc, v0=v0)
    eig_vals = eig_vals[::-1]
    eig_vals = eig_vals.reshape(-1, 1)  # make a column vector
    eig_vects = eig_vects[:, ::-1]

    logger.info(
        "- time for eigenfactorization with k = %d is %g sec", n_pc, time() - start
    )

    if (eig_vals > 0).sum() < n_pc:
        n_pc = (eig_vals > 0).sum()
        eig_vals = eig_vals[:n_pc, :]
        eig_vects = eig_vects[:, :n_pc]
        logger.warning("Warning: n_pc changed to %d for positive eigenvalues", n_pc)

    logger.info(
        f"- 1st eigv : {eig_vals[0]}, {n_pc}-th eigv : {eig_vals[-1]}, "
        f"ratio: {eig_vals[-1] / eig_vals[0]}"
    )
    return eig_vals, eig_vects


def eigen_factorize_cov_mat(
    cov_mat: Union[CovarianceMatrix, CovKernelAsLinop],
    n_pc: int,
    random_state: Optional[Union[int, RandomState, Generator]] = None,
) -> CovViaEigenFactorization:
    """
    Return an eigen factorized covariance matrix from the input covariance matrix.

    Parameters
    ----------
    cov_mat : Union[CovarianceMatrix, CovKernelAsLinop]
        The covariance matrix instance to decompose.
    n_pc : int
        Number of principal component in the matrix.
    random_state: Optional[Union[int, np.random.Generator, np.random.RandomState]]
        Pseudorandom number generator state used to generate resamples.
        If `random_state` is ``None`` (or `np.random`), the
        `numpy.random.RandomState` singleton is used.
        If `random_state` is an int, a new ``RandomState`` instance is used,
        seeded with `random_state`.
        If `random_state` is already a ``Generator`` or ``RandomState``
        instance then that instance is used.

    Returns
    -------
    CovViaEigenFactorization
        Decomposed matrix instance.
    """
    if isinstance(cov_mat, CovViaEigenFactorization):
        return cov_mat
    return CovViaEigenFactorization(
        get_linop_eigen_factorization(cov_mat, cov_mat.shape[0], n_pc, random_state)
    )


def get_explained_var(
    eigval: NDArrayFloat,
    cov_mat: Optional[CovarianceMatrix] = None,
    trace_cov_mat: Optional[float] = None,
) -> NDArrayFloat:
    """Return the variance explained by each eigen value."""
    if trace_cov_mat is not None:
        return eigval / trace_cov_mat
    if cov_mat is not None:
        return eigval / cov_mat.get_trace()
    else:
        raise ValueError("You must provide a Covariance matrix instance or the trace !")
