"""Energy and Potts order parameter.

Convention (see design.md A.0): H = -J sum delta(s_i, s_j), J=1.
total_energy returns the dimensionless integer-valued total (cast to float),
each bond counted exactly once via the right+down trick on PBC.
"""
import numpy as np


def total_energy(lattice: np.ndarray, neighbors: np.ndarray) -> float:
    assert lattice.dtype == np.int8, f"lattice dtype must be int8, got {lattice.dtype}"
    assert lattice.ndim == 2 and lattice.shape[0] == lattice.shape[1]
    L = lattice.shape[0]
    flat = lattice.ravel()
    e = 0
    # Count each bond once: for every site, only its down (idx 1) and right
    # (idx 3) neighbors. Under PBC this enumerates all 2*L*L bonds exactly once.
    for site in range(L * L):
        s = flat[site]
        if s == flat[neighbors[site, 1]]:
            e -= 1
        if s == flat[neighbors[site, 3]]:
            e -= 1
    return float(e)


def state_populations(lattice: np.ndarray, q: int) -> np.ndarray:
    assert lattice.dtype == np.int8
    assert q >= 2
    counts = np.bincount(lattice.ravel(), minlength=q).astype(np.float64)
    return counts / lattice.size


def order_parameter(lattice: np.ndarray, q: int) -> float:
    populations = state_populations(lattice, q)
    rho_max = populations.max()
    return float((q * rho_max - 1.0) / (q - 1))
