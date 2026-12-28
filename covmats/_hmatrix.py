# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Antoine COLLET

"""
Hierarchical matrix (H-matrix) representation of a kernel covariance matrix.

The construction has three steps:

1. *Cluster tree*: the points are recursively split in two halves along the longest
   side of their bounding box (:py:func:`_build_cluster_tree`).
2. *Block tree*: starting from the whole matrix, a block is compressed if its two
   clusters are far enough from each other, and split in four otherwise.
3. *Compression*: adaptive cross approximation (ACA), which only evaluates a few rows
   and columns of the block, then truncated SVD (:py:func:`_compress_blocks`).

Implementation note: the leaves of the cluster tree are padded so that all the clusters
of a level have the same size. All the blocks of a level then have the same shape and
are compressed together with vectorized operations, rather than one by one in a slow
Python loop. The padding points are copies of actual points: they do not change the
rank of the blocks, and they are given a null weight in the products.
"""

from __future__ import annotations

from typing import Callable, List, NamedTuple, Optional, Tuple, Union

import numpy as np
from scipy.spatial.distance import cdist

from covmats._covariances import CovKernelAsLinop, _scale_points
from covmats._types import NDArrayFloat, NDArrayInt

# Upper bound for the number of floats of the work arrays of a batch of blocks (128 MB)
_MAX_BATCH_FLOATS: int = 2**24


class _ClusterTree(NamedTuple):
    """
    Perfectly balanced binary tree. The cluster c of level l covers the positions
    ``[c * size, (c + 1) * size)`` with ``size = leaf_size * 2 ** (depth - l)``.
    """

    depth: int  # level of the leaves, the root being the level 0
    leaf_size: int  # number of positions per leaf, padding included
    pts: NDArrayFloat  # coordinates for each position, (n_pos, n_dim)
    positions: NDArrayInt  # position of each of the original points (n_pts,)
    lower: List[NDArrayFloat]  # per level, lower corner of the bounding boxes
    upper: List[NDArrayFloat]  # per level, upper corner of the bounding boxes

    def cluster_size(self, level: int) -> int:
        """Return the number of positions of the clusters of the given level."""
        return self.leaf_size * 2 ** (self.depth - level)


def _build_cluster_tree(pts: NDArrayFloat, leaf_size: int) -> _ClusterTree:
    """Build the tree by bisection, with at most `leaf_size` (>= 2) points per leaf."""
    n_pts = pts.shape[0]
    depth = 0
    while -(-n_pts // 2**depth) > leaf_size:
        depth += 1

    clusters: List[NDArrayInt] = [np.arange(n_pts)]
    for _ in range(depth):
        halves: List[NDArrayInt] = []
        for ids in clusters:
            axis = np.argmax(np.ptp(pts[ids], axis=0))
            ids = ids[np.argsort(pts[ids, axis], kind="stable")]
            mid = (ids.size + 1) // 2
            halves += [ids[:mid], ids[mid:]]
        clusters = halves

    size = max(ids.size for ids in clusters)
    padded = np.empty((len(clusters), size), dtype=np.int64)
    positions = np.empty(n_pts, dtype=np.int64)
    for c, ids in enumerate(clusters):
        padded[c, : ids.size] = ids
        padded[c, ids.size :] = ids[-1]
        positions[ids] = c * size + np.arange(ids.size)

    pos_pts = pts[padded.ravel()]
    lower, upper = [], []
    for level in range(depth + 1):
        per_cluster = pos_pts.reshape(2**level, -1, pts.shape[1])
        lower.append(per_cluster.min(axis=1))
        upper.append(per_cluster.max(axis=1))
    return _ClusterTree(depth, size, pos_pts, positions, lower, upper)


def _is_admissible(
    tree: _ClusterTree, level: int, s: NDArrayInt, t: NDArrayInt, eta: float
) -> NDArrayInt:
    """Whether ``min(diam(s), diam(t)) <= eta * dist(s, t)`` for each pair (s, t)."""
    lo, up = tree.lower[level], tree.upper[level]
    gap = np.maximum(0.0, np.maximum(lo[s] - up[t], lo[t] - up[s]))
    dist = np.linalg.norm(gap, axis=1)
    diam = np.linalg.norm(up - lo, axis=1)
    return (dist > 0.0) & (np.minimum(diam[s], diam[t]) <= eta * dist)


def _kernel_rows(kernel: Callable, x: NDArrayFloat, Y: NDArrayFloat) -> NDArrayFloat:
    """Return ``k(|x_b - Y_bj|)``, shape (B, n), for x (B, d) and Y (B, n, d)."""
    diff = Y - x[:, None, :]
    return kernel(np.sqrt(np.einsum("bjd,bjd->bj", diff, diff)))


def _closest_rows(X: NDArrayFloat, Y: NDArrayFloat, n: int) -> NDArrayInt:
    """Return, for each block, the n points of X closest to the bounding box of Y."""
    lo, up = Y.min(axis=1, keepdims=True), Y.max(axis=1, keepdims=True)
    gap = np.maximum(0.0, np.maximum(lo - X, X - up))
    sqdist = np.einsum("bid,bid->bi", gap, gap)
    return np.argsort(sqdist, axis=1, kind="stable")[:, :n]


def _aca(
    kernel: Callable,
    X: NDArrayFloat,
    Y: NDArrayFloat,
    tol: float,
    max_rank: int,
    rng: np.random.Generator,
) -> Tuple[NDArrayFloat, NDArrayFloat, NDArrayInt]:
    """
    Partially pivoted adaptive cross approximation of a batch of blocks.

    Parameters
    ----------
    kernel : Callable
        Covariance kernel.
    X, Y : NDArrayFloat
        Coordinates of the rows and columns of the blocks, with shape (B, m, d).
    tol : float
        Target for the Frobenius norm of the error of each block.
    max_rank : int
        Maximum number of crosses.
    rng : np.random.Generator
        To sample the entries used to verify the convergence.

    Returns
    -------
    Tuple[NDArrayFloat, NDArrayFloat, NDArrayInt]
        U and V with shapes (B, m, r) such that the blocks are U @ V^T, and a mask (B,)
        which is False for the blocks which have not converged.
    """
    n_blocks, m, _ = X.shape
    U = np.zeros((n_blocks, max_rank, m))
    V = np.zeros((n_blocks, max_rank, m))
    converged = np.zeros(n_blocks, dtype=bool)

    # The usual stopping criterion (norm of the last cross) can be fooled, e.g. if a
    # subset of the rows is not coupled with the ones visited so far. It is verified
    # on some entries, `resid` being the exact error of the current approximation:
    # - `n_check` random ones, from which the norm of the error is estimated;
    # - the ones between the closest points of the two clusters. For short correlation
    #   lengths they may be the only significant ones, and random entries miss them.
    all_b = np.arange(n_blocks)[:, None]
    n_check = max(32, 2 * m)
    n_near = min(4, m)
    i_near, j_near = _closest_rows(X, Y, n_near), _closest_rows(Y, X, n_near)
    i_chk = np.hstack(
        [rng.integers(m, size=(n_blocks, n_check)), np.repeat(i_near, n_near, axis=1)]
    )
    j_chk = np.hstack(
        [rng.integers(m, size=(n_blocks, n_check)), np.tile(j_near, (1, n_near))]
    )
    diff = X[all_b, i_chk] - Y[all_b, j_chk]
    resid = kernel(np.sqrt(np.einsum("bjd,bjd->bj", diff, diff)))

    used = np.zeros((n_blocks, m), dtype=bool)
    row = i_near[:, 0]  # first pivot
    act = np.arange(n_blocks)  # blocks still being processed
    rank = 0

    while act.size != 0 and rank < max_rank:
        i = row[act]
        used[act, i] = True
        # Residual of the pivot row, then of the column of its largest entry
        r = _kernel_rows(kernel, X[act, i], Y[act])
        r -= np.einsum("bk,bkn->bn", U[act, :rank, i], V[act, :rank])
        j = np.argmax(np.abs(r), axis=1)
        pivot = r[np.arange(act.size), j]
        c = _kernel_rows(kernel, Y[act, j], X[act])
        c -= np.einsum("bk,bkm->bm", V[act, :rank, j], U[act, :rank])
        # A null row is already exactly represented: this cross does not bring anything
        ok = np.abs(pivot) > np.finfo(np.float64).tiny
        c[~ok] = 0.0
        r[ok] /= pivot[ok, None]
        r[~ok] = 0.0
        U[act, rank] = c
        V[act, rank] = r
        rank += 1

        ab = act[:, None]
        resid[act] -= (
            c[np.arange(act.size)[:, None], i_chk[act]]
            * (r[np.arange(act.size)[:, None], j_chk[act]])
        )
        last = np.linalg.norm(c, axis=1) * np.linalg.norm(r, axis=1)
        sampled = m * np.sqrt(np.mean(resid[act, :n_check] ** 2, axis=1))
        closest = np.linalg.norm(resid[act, n_check:], axis=1)
        small = last <= tol
        done = small & (sampled <= tol) & (closest <= tol)

        # Next pivot: largest entry of the last column among the rows not visited yet,
        # or the worst of the sampled entries if the usual criterion has been fooled.
        score = np.where(used[act], -1.0, np.abs(c))
        nxt = np.argmax(score, axis=1)
        err = np.where(used[ab, i_chk[act]], -1.0, np.abs(resid[act]))
        worst = i_chk[act, np.argmax(err, axis=1)]
        row[act] = np.where(small, worst, nxt)

        converged[act[done]] = True
        act = act[~done]

    return U[:, :rank].transpose(0, 2, 1), V[:, :rank].transpose(0, 2, 1), converged


def _compress_blocks(
    kernel: Callable,
    X: NDArrayFloat,
    Y: NDArrayFloat,
    tol: float,
    max_rank: int,
    rng: np.random.Generator,
) -> Tuple[NDArrayInt, NDArrayFloat, NDArrayFloat, NDArrayInt]:
    """
    Return the convergence mask of the blocks, and the low-rank factors U and V and the
    ranks of the **converged ones only**.

    The columns of U and V beyond the rank of each block are meaningless.
    """
    # ACA gives a sub-optimal rank: ask for a bit more accuracy, then truncate
    U, V, converged = _aca(kernel, X, Y, 0.25 * tol, max_rank, rng)
    qu, ru = np.linalg.qr(U[converged])
    qv, rv = np.linalg.qr(V[converged])
    w, s, zt = np.linalg.svd(ru @ rv.transpose(0, 2, 1))
    # Discard as many singular values as possible with sqrt(sum(s^2)) <= tol / 2
    tail = np.sqrt(np.cumsum(s[:, ::-1] ** 2, axis=1))[:, ::-1]
    ranks = np.count_nonzero(tail > 0.5 * tol, axis=1)
    return converged, (qu @ w) * s[:, None, :], qv @ zt.transpose(0, 2, 1), ranks


class _LevelFactors(NamedTuple):
    r"""
    Low-rank blocks :math:`U_b V_b^T` of one level, and their transposes.

    A block b = (s, t) provides the columns of :math:`U_b` to the cluster s, and the
    ones of :math:`V_b` to the cluster t. All the columns of a cluster are contiguous,
    so that a product only requires two (BLAS) dense products per cluster.
    """

    size: int  # number of positions per cluster
    columns: NDArrayFloat  # columns of U and V, stored as rows, (n_cols, size)
    offsets: NDArrayInt  # columns offsets[c]:offsets[c + 1] belong to the cluster c
    partners: NDArrayInt  # for a column of U, index of the same column of V, and v.v.

    def add_product(self, Z: NDArrayFloat, Y: NDArrayFloat) -> None:
        """Add the product of the blocks (and of their transposes) with Z to Y."""
        coefs = np.empty((self.columns.shape[0], *Z.shape[1:]))
        clusters = [
            (slice(a, b), slice(c * self.size, (c + 1) * self.size))
            for c, (a, b) in enumerate(zip(self.offsets[:-1], self.offsets[1:]))
            if b > a
        ]
        for cols, pos in clusters:
            coefs[cols] = self.columns[cols] @ Z[pos]
        coefs = coefs[self.partners]
        for cols, pos in clusters:
            Y[pos] += self.columns[cols].T @ coefs[cols]


class _LevelFactorsBuilder:
    """Gather the low-rank factors of the blocks of a level."""

    def __init__(self, size: int, n_clusters: int) -> None:
        self.size, self.n_clusters = size, n_clusters
        self.U: List[NDArrayFloat] = []
        self.V: List[NDArrayFloat] = []
        self.s: List[NDArrayInt] = []
        self.t: List[NDArrayInt] = []

    def add(
        self,
        U: NDArrayFloat,
        V: NDArrayFloat,
        ranks: NDArrayInt,
        s: NDArrayInt,
        t: NDArrayInt,
    ) -> None:
        """Add the first ``ranks[b]`` columns of each U[b] and V[b]."""
        keep = np.arange(U.shape[2]) < ranks[:, None]
        self.U.append(U.transpose(0, 2, 1)[keep])
        self.V.append(V.transpose(0, 2, 1)[keep])
        self.s.append(np.repeat(s, ranks))
        self.t.append(np.repeat(t, ranks))

    def build(self) -> _LevelFactors:
        """Sort the columns by cluster."""
        cluster = np.concatenate(self.s + self.t)
        order = np.argsort(cluster, kind="stable")
        new_index = np.empty_like(order)
        new_index[order] = np.arange(order.size)
        partners = new_index[(order + order.size // 2) % max(1, order.size)]
        columns = np.empty((order.size, self.size))
        start = 0
        for chunks in (self.U, self.V):
            while chunks:  # release the memory progressively
                chunk = chunks.pop(0)
                columns[new_index[start : start + chunk.shape[0]]] = chunk
                start += chunk.shape[0]
        offsets = np.searchsorted(cluster[order], np.arange(self.n_clusters + 1))
        return _LevelFactors(self.size, columns, offsets, partners)


class CovKernelAsLinopViaHMatrix(CovKernelAsLinop):
    r"""
    Kernel covariance matrix stored as a hierarchical matrix (H-matrix).

    The interactions between groups of points which are far from each other are
    approximated with low-rank matrices, and only the interactions between close points
    are stored densely. The memory and the cost of matrix-vector products are
    in :math:`\mathcal{O}(n \log n)` instead of :math:`\mathcal{O}(n^2)`, for
    **any set of points** (scattered data, unstructured meshes, regular grids with
    inactive cells...), whereas :py:class:`CovKernelAsLinopViaFFT` is limited to
    complete regular grids -- where it remains the best choice.

    Notes
    -----
    - The approximation :math:`\widetilde{\mathbf{K}}` is symmetric by construction and
      its error is controlled by `tol`:

      .. math::
          \lVert \mathbf{K} - \widetilde{\mathbf{K}} \rVert_F \lesssim
          \mathrm{tol} \, \lVert \mathbf{K} \rVert_F

      The control relies on sampled entries: it is an estimate, not a strict bound. It
      may be exceeded by a factor of a few units for kernels with a discontinuous
      derivative at their range (e.g. spherical).
    - The eigenvalues are shifted by :math:`\mathrm{tol} \, \lVert \mathbf{K} \rVert_F`
      at most. The approximation may consequently not be positive definite if the
      smallest eigenvalue of :math:`\mathbf{K} + \tau^2 \mathbf{I}` is lower than that.
      In such a case, decrease `tol` or increase the `nugget`.
    - All operations, including :py:meth:`CovKernelAsLinop.todense`, refer to the
      approximated matrix, so that they are consistent with each other. The diagonal is
      exact.
    - The compression is efficient if the kernel is smooth away from the origin
      (exponential, Gaussian, Matérn, ...), and less so otherwise (spherical). Blocks
      which cannot be compressed are split, and stored densely as a last resort: the
      result remains accurate, but the memory gain is reduced.
    - :py:meth:`CovKernelAsLinop.solve` is iterative. Covariance matrices being
      ill-conditioned, `is_use_preconditioner` is highly recommended to solve systems.
    - The efficiency decreases with the number of dimensions. It is meant
      for 1D, 2D and 3D domains.

    See :cite:t:`hackbuschHierarchicalMatricesAlgorithms2015` for the theory of
    H-matrices and :cite:t:`bebendorfApproximationBoundaryElement2000` for the adaptive
    cross approximation.

    See Also
    --------
    CovKernelAsLinop : Exact dense matrix.
    CovKernelAsLinopViaFFT : Exact and faster, but for regular grids only.

    Examples
    --------
    >>> import numpy as np
    >>> import covmats
    >>> rng = np.random.default_rng(0)
    >>> pts = rng.random(size=(2000, 2))  # scattered points
    >>> def kernel(d):
    ...     return np.exp(-d)
    >>> cov = covmats.CovKernelAsLinopViaHMatrix(pts, kernel, 0.3, tol=1e-6)
    >>> exact = covmats.CovKernelAsLinop(pts, kernel, 0.3)
    >>> x = rng.standard_normal(2000)
    >>> bool(np.linalg.norm(cov @ x - exact @ x) < 1e-5 * np.linalg.norm(exact @ x))
    True
    >>> cov.nbytes < 2000**2 * 8  # smaller than the dense matrix
    True
    """

    __slots__: List[str] = [
        "_tol",
        "_positions",
        "_near",
        "_near_leaves",
        "_far",
        "_n_far_blocks",
    ]

    def __init__(
        self,
        pts: NDArrayFloat,
        kernel: Callable,
        len_scale: Union[float, NDArrayFloat],
        nugget: float = 0.0,
        k: Optional[int] = None,
        is_use_preconditioner: bool = False,
        tol: float = 1e-6,
        eta: float = 2.0,
        leaf_size: int = 64,
        max_rank: int = 128,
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
            with one length per dimension (anisotropic). The clusters are built from
            the scaled coordinates, and hence are adapted to the anisotropy.
        nugget : float, optional
            Nugget effect :math:`\tau^2 \geq 0`: an absolute variance (same units as
            the kernel) added to the diagonal of the covariance matrix,
            :math:`\mathbf{C} = \mathbf{K} + \tau^2 \mathbf{I}`. It improves the
            conditioning. By default 0.0 (no nugget).
        k : Optional[int], optional
            Number of neighbors used to build the preconditioner when
            `is_use_preconditioner` is True. By default 30 for "vecchia" and 100 for
            "local" (or the number of points if it is lower).
        is_use_preconditioner : bool, optional
            Whether to build a sparse preconditioner at instance creation and
            use it when solving :math:`\mathbf{Ax} = \mathbf{b}` systems with
            :py:meth:`CovKernelAsLinop.solve`. By default False.
        tol : float, optional
            Target relative error (Frobenius norm) of the approximation. The lower, the
            more expensive. By default 1e-6.
        eta : float, optional
            Admissibility parameter: a block is compressed if the smallest diameter of
            its two clusters is lower than `eta` times the distance between
            them. Larger values give fewer and larger blocks, but with higher ranks.
            By default 2.0.
        leaf_size : int, optional
            Maximum number of points of the smallest clusters (at least 2). By default
            64.
        max_rank : int, optional
            Blocks requiring a higher rank are split. By default 128.
        preconditioner : {"vecchia", "local"}, optional
            Type of preconditioner, see :py:class:`CovKernelAsLinop`. By default
            "vecchia".
        """
        if not 0.0 < tol < 1.0:
            raise ValueError(f"`tol` must be in ]0, 1[ (got {tol})!")
        if not eta > 0.0:
            raise ValueError(f"`eta` must be > 0 (got {eta})!")
        if leaf_size < 2:
            raise ValueError(f"`leaf_size` must be >= 2 (got {leaf_size})!")
        if max_rank < 1:
            raise ValueError(f"`max_rank` must be >= 1 (got {max_rank})!")
        super().__init__(
            pts,
            kernel,
            len_scale,
            nugget=nugget,
            k=k,
            is_use_preconditioner=is_use_preconditioner,
            preconditioner=preconditioner,
        )
        self._tol: float = float(tol)
        self._build(eta, int(leaf_size), int(max_rank))

    def _estimate_norm(
        self, scaled_pts: NDArrayFloat, rng: np.random.Generator, n_rows: int = 128
    ) -> float:
        """Estimate the Frobenius norm of K from some of its rows."""
        n = self.n_pts
        rows = np.arange(n)
        if n > n_rows:
            rows = rng.choice(n, n_rows, replace=False)
        sq = 0.0
        for i in rows:
            d = np.linalg.norm(scaled_pts - scaled_pts[i], axis=1)
            sq += float(np.sum(self._kernel(d) ** 2))
        return float(np.sqrt(sq * n / rows.size))

    def _build(self, eta: float, leaf_size: int, max_rank: int) -> None:
        """Build the near field (dense blocks) and the far field (low-rank blocks)."""
        scaled_pts = _scale_points(self._pts, self._len_scale)
        # Local generator with a fixed seed: the approximation is reproducible
        rng = np.random.default_rng(0)
        tree = _build_cluster_tree(scaled_pts, leaf_size)
        n_pos, n_dim = tree.pts.shape
        self._positions: NDArrayInt = tree.positions

        # The squared error is distributed over the blocks according to their number of
        # entries, so that the sum over all blocks is (tol * |K|)^2.
        tol_per_entry = self._tol * self._estimate_norm(scaled_pts, rng) / n_pos

        self._far: List[_LevelFactors] = []
        self._n_far_blocks: int = 0
        # Only the pairs (s, t) with s <= t are considered: the matrix is symmetric
        s, t = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
        for level in range(tree.depth + 1):
            size = tree.cluster_size(level)
            pts_l = tree.pts.reshape(-1, size, n_dim)
            is_far = _is_admissible(tree, level, s, t, eta)
            # Beyond size // 2, a low-rank block is larger than a dense one
            rank_cap = min(max_rank, size // 2)
            if rank_cap == 0:
                is_far[:] = False
            idx = np.flatnonzero(is_far)
            builder = _LevelFactorsBuilder(size, 2**level)
            # Batches with a bounded memory
            batch = max(1, _MAX_BATCH_FLOATS // (2 * size * max(rank_cap, n_dim)))
            for start in range(0, idx.size, batch):
                b = idx[start : start + batch]
                converged, U, V, ranks = _compress_blocks(
                    self._kernel,
                    pts_l[s[b]],
                    pts_l[t[b]],
                    tol_per_entry * size,
                    rank_cap,
                    rng,
                )
                is_far[b[~converged]] = False  # split below
                builder.add(U, V, ranks, s[b[converged]], t[b[converged]])
                self._n_far_blocks += ranks.size

            if idx.size != 0:
                self._far.append(builder.build())

            s, t = s[~is_far], t[~is_far]
            if level < tree.depth:
                diag = s == t
                sd, so, to = s[diag], s[~diag], t[~diag]
                s = 2 * np.concatenate([sd, sd, sd, so, so, so, so])
                t = 2 * np.concatenate([sd, sd, sd, to, to, to, to])
                nd, no = sd.size, so.size
                s += np.repeat([0, 0, 1, 0, 0, 1, 1], [nd] * 3 + [no] * 4)
                t += np.repeat([0, 1, 1, 0, 1, 0, 1], [nd] * 3 + [no] * 4)

        # What remains is stored densely, one row of blocks per leaf
        off = s != t
        rows, cols = np.concatenate([s, t[off]]), np.concatenate([t, s[off]])
        order = np.lexsort((cols, rows))
        splits = np.searchsorted(rows[order], np.arange(1, 2**tree.depth))
        self._near_leaves: List[NDArrayInt] = np.split(cols[order], splits)
        leaves = tree.pts.reshape(-1, tree.leaf_size, n_dim)
        self._near: List[NDArrayFloat] = [
            self._kernel(cdist(leaves[i], leaves[j].reshape(-1, n_dim)))
            for i, j in enumerate(self._near_leaves)
        ]

    @property
    def tol(self) -> float:
        """Return the target relative error of the approximation."""
        return self._tol

    @property
    def nbytes(self) -> int:
        """Return the memory used to store the matrix, in bytes."""
        near = sum(a.nbytes for a in (*self._near, *self._near_leaves))
        far = sum(
            f.columns.nbytes + f.offsets.nbytes + f.partners.nbytes for f in self._far
        )
        return near + far + self._positions.nbytes

    @property
    def compression_ratio(self) -> float:
        """Return the memory of the dense matrix divided by :py:attr:`nbytes`."""
        return 8.0 * self.n_pts**2 / self.nbytes

    @property
    def mean_rank(self) -> float:
        """Return the average rank of the compressed blocks (0.0 if there is none)."""
        n_cols = sum(f.columns.shape[0] for f in self._far)
        return 0.5 * n_cols / max(1, self._n_far_blocks)

    def _kernel_matvec(self, x: NDArrayFloat) -> NDArrayFloat:
        """Return K times the vector x (without nugget)."""
        return self._kernel_matmat(x)

    def _kernel_matmat(self, X: NDArrayFloat) -> NDArrayFloat:
        """Return K times X, with shape (n,) or (n, m) (without nugget)."""
        # The padding positions remain null
        size, tail = self._near[0].shape[0], X.shape[1:]
        Z = np.zeros((len(self._near) * size, *tail))
        Z[self._positions] = X
        Z_leaves = Z.reshape(-1, size, *tail)
        Y = np.empty_like(Z)
        for i, (block, leaves) in enumerate(zip(self._near, self._near_leaves)):
            Y[i * size : (i + 1) * size] = block @ Z_leaves[leaves].reshape(-1, *tail)
        for factors in self._far:
            factors.add_product(Z, Y)
        return Y[self._positions]

    def _kernel_todense(self) -> NDArrayFloat:
        """Return the approximation of K (without nugget) as a dense matrix."""
        out = np.empty(self.shape)
        for start in range(0, self.n_pts, 256):
            stop = min(start + 256, self.n_pts)
            E = np.zeros((self.n_pts, stop - start))
            E[np.arange(start, stop), np.arange(stop - start)] = 1.0
            out[:, start:stop] = self._kernel_matmat(E)
        return out
