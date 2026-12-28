from importlib import resources

import numpy as np
import scipy as sp

from covmats._sparse_helpers import SparseCholeskyFactor


def load_precision_example_4225x() -> sp.sparse.csc_array:
    with (
        resources.files("covmats.data")
        .joinpath("precision_example_4225x.mtx")
        .open("rb")
    ) as f:
        try:
            return sp.io.mmread(f, spmatrix=False).tocsc()
        except TypeError:
            # Older scipy versions
            return sp.sparse.csc_array(sp.io.mmread(f))


def load_precision_example_4225x_SCF() -> SparseCholeskyFactor:
    files = resources.files("covmats.data")
    factors = []
    for name in ("L", "D"):
        with files.joinpath(f"precision_example_4225x_{name}.mtx").open("rb") as f:
            try:
                factors.append(sp.io.mmread(f, spmatrix=False).tocsc())
            except TypeError:
                # Older scipy versions
                factors.append(sp.sparse.csc_array(sp.io.mmread(f)))
    with files.joinpath("precision_example_4225x_P.txt").open("r") as f:
        P = np.loadtxt(f)
    return SparseCholeskyFactor(factors[0], factors[1], P)
