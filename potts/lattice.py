"""Lattice initialization and neighbor table for 2D square lattice with PBC.

Convention (see design.md A.0): site indices are flat (row-major), so site
(i, j) maps to flat = i * L + j. Neighbors stored as (n_sites, 4) int32:
columns are [up, down, left, right]. PBC handled at construction time.
"""
import numpy as np


def make_lattice(L: int, q: int, rng: np.random.Generator) -> np.ndarray:
    assert L >= 2, f"L must be >= 2, got {L}"
    assert 2 <= q < 128, f"q must be in [2, 128) for int8 storage, got {q}"
    return rng.integers(0, q, size=(L, L), dtype=np.int8)


def neighbor_table(L: int) -> np.ndarray:
    assert L >= 2, f"L must be >= 2, got {L}"
    nbrs = np.empty((L * L, 4), dtype=np.int32)
    for i in range(L):
        for j in range(L):
            site = i * L + j
            nbrs[site, 0] = ((i - 1) % L) * L + j
            nbrs[site, 1] = ((i + 1) % L) * L + j
            nbrs[site, 2] = i * L + (j - 1) % L
            nbrs[site, 3] = i * L + (j + 1) % L
    return nbrs
