"""Energy correctness + incremental update consistency."""
import numpy as np

from potts.lattice import make_lattice, neighbor_table
from potts.energy import total_energy, state_populations, order_parameter
from potts.metropolis import metropolis_sweep


def test_total_energy_ground_state():
    """All spins identical: every bond contributes -1, total = -2*L*L."""
    L = 6
    lattice = np.zeros((L, L), dtype=np.int8)
    nbrs = neighbor_table(L)
    e = total_energy(lattice, nbrs)
    assert e == -2 * L * L


def test_total_energy_per_site_at_T0():
    """Per-site ground state energy = -z/2 = -2."""
    L = 8
    lattice = np.full((L, L), 3, dtype=np.int8)
    nbrs = neighbor_table(L)
    e_per_site = total_energy(lattice, nbrs) / (L * L)
    assert e_per_site == -2.0


def test_order_parameter_ground_state():
    L = 5
    lattice = np.zeros((L, L), dtype=np.int8)
    assert order_parameter(lattice, q=4) == 1.0


def test_state_populations_uniform_disorder():
    """Random infinite-T configuration: rho_max → 1/q in expectation."""
    rng = np.random.default_rng(42)
    lattice = make_lattice(L=64, q=4, rng=rng)
    rho = state_populations(lattice, q=4)
    assert abs(rho.sum() - 1.0) < 1e-12
    # statistical: each fraction should be near 0.25 within a few % at L=64
    assert np.all(np.abs(rho - 0.25) < 0.05)


def test_incremental_energy_consistency():
    """E0 + sum(dE) bit-identical to total_energy(final) over many sweeps."""
    L = 8
    q = 3
    rng = np.random.default_rng(123)
    lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)
    np.random.seed(123)
    E_running = total_energy(lattice, nbrs)
    for _ in range(50):
        _, dE = metropolis_sweep(lattice, nbrs, q, beta=0.7)
        E_running += dE
    E_full = total_energy(lattice, nbrs)
    # Both sides are integer-valued in J=1 units; expect exact equality.
    assert E_running == E_full
