"""Lattice + neighbor table sanity."""
import numpy as np
import pytest

from potts.lattice import make_lattice, neighbor_table


def test_make_lattice_shape_and_dtype():
    rng = np.random.default_rng(0)
    lat = make_lattice(L=8, q=5, rng=rng)
    assert lat.shape == (8, 8)
    assert lat.dtype == np.int8
    assert lat.min() >= 0 and lat.max() <= 4


def test_neighbor_table_shape():
    nbrs = neighbor_table(L=4)
    assert nbrs.shape == (16, 4)
    assert nbrs.dtype == np.int32


def test_neighbor_table_pbc_corner():
    # site (0,0) at flat=0; neighbors should wrap.
    L = 4
    nbrs = neighbor_table(L)
    # up of (0,0) = (L-1, 0) = (L-1)*L = 12
    assert nbrs[0, 0] == 12
    # down of (0,0) = (1, 0) = L = 4
    assert nbrs[0, 1] == 4
    # left of (0,0) = (0, L-1) = L-1 = 3
    assert nbrs[0, 2] == 3
    # right of (0,0) = (0, 1) = 1
    assert nbrs[0, 3] == 1


def test_neighbor_table_symmetry():
    """If j is up-neighbor of i, then i is down-neighbor of j."""
    L = 6
    nbrs = neighbor_table(L)
    for i in range(L * L):
        up_of_i = nbrs[i, 0]
        assert nbrs[up_of_i, 1] == i
        right_of_i = nbrs[i, 3]
        assert nbrs[right_of_i, 2] == i


def test_make_lattice_rejects_bad_q():
    rng = np.random.default_rng(0)
    with pytest.raises(AssertionError):
        make_lattice(L=4, q=1, rng=rng)
    with pytest.raises(AssertionError):
        make_lattice(L=4, q=200, rng=rng)
