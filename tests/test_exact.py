"""Brute-force enumeration vs MC.

L=2 q=2 (16 配置) 跑得飞快, 作为 unit test;L=4 q=3 (~10^7 配置) 标 slow。
"""
import itertools
import numpy as np
import pytest

from potts.lattice import neighbor_table
from potts.energy import total_energy, state_populations
from potts.metropolis import metropolis_sweep


def _enumerate_thermal_averages(L: int, q: int, beta: float) -> tuple[float, float]:
    """Brute force partition sum over q^(L*L) configs.
    Returns (⟨e⟩, ⟨rho_max⟩) per site."""
    nbrs = neighbor_table(L)
    n_sites = L * L
    Z = 0.0
    e_acc = 0.0
    rho_acc = 0.0
    for config in itertools.product(range(q), repeat=n_sites):
        lat = np.array(config, dtype=np.int8).reshape(L, L)
        E = total_energy(lat, nbrs)
        w = np.exp(-beta * E)
        Z += w
        e_acc += w * E / n_sites
        rho_acc += w * state_populations(lat, q).max()
    return e_acc / Z, rho_acc / Z


def test_exact_L2_q3():
    """81 configurations, instant. q=3 ground truth at T = 1.0 (near Tc≈0.995)."""
    L, q = 2, 3
    beta = 1.0
    e_exact, rho_exact = _enumerate_thermal_averages(L, q, beta)
    assert -2.0 <= e_exact <= 0.0
    assert 1.0 / q <= rho_exact <= 1.0

    lat = np.zeros((L, L), dtype=np.int8)
    nbrs = neighbor_table(L)
    np.random.seed(202)
    for _ in range(2000):
        metropolis_sweep(lat, nbrs, q, beta)
    es, rhos = [], []
    for _ in range(20000):
        metropolis_sweep(lat, nbrs, q, beta)
        es.append(total_energy(lat, nbrs) / (L * L))
        rhos.append(state_populations(lat, q).max())
    e_mc = float(np.mean(es))
    rho_mc = float(np.mean(rhos))
    assert abs(e_mc - e_exact) < 0.05, f"e: MC {e_mc:.4f} vs exact {e_exact:.4f}"
    assert abs(rho_mc - rho_exact) < 0.05, f"rho: MC {rho_mc:.4f} vs exact {rho_exact:.4f}"


def test_exact_L2_q2():
    """16 configurations, instant. T = 1.5 (above Tc≈1.135)."""
    L, q = 2, 2
    beta = 1 / 1.5
    e_exact, rho_exact = _enumerate_thermal_averages(L, q, beta)
    # Sanity bounds
    assert -2.0 <= e_exact <= 0.0
    assert 0.5 <= rho_exact <= 1.0

    # MC at same point (long run, tiny system).
    lat = np.zeros((L, L), dtype=np.int8)
    nbrs = neighbor_table(L)
    np.random.seed(99)
    for _ in range(2000):
        metropolis_sweep(lat, nbrs, q, beta)
    es, rhos = [], []
    for _ in range(20000):
        metropolis_sweep(lat, nbrs, q, beta)
        es.append(total_energy(lat, nbrs) / (L * L))
        rhos.append(state_populations(lat, q).max())
    e_mc = float(np.mean(es))
    rho_mc = float(np.mean(rhos))
    # L=2 系统极小, 自相关短, 20000 步统计应 < 2% 误差
    assert abs(e_mc - e_exact) < 0.05, f"e: MC {e_mc:.4f} vs exact {e_exact:.4f}"
    assert abs(rho_mc - rho_exact) < 0.05, f"rho: MC {rho_mc:.4f} vs exact {rho_exact:.4f}"


@pytest.mark.slow
def test_exact_L4_q3():
    """3^16 ≈ 4.3×10^7 configs, ~分钟级。design.md A.6 钦定的 ground truth。"""
    L, q = 4, 3
    beta = 1.0
    e_exact, _ = _enumerate_thermal_averages(L, q, beta)
    lat = np.zeros((L, L), dtype=np.int8)
    nbrs = neighbor_table(L)
    np.random.seed(101)
    for _ in range(5000):
        metropolis_sweep(lat, nbrs, q, beta)
    es = []
    for _ in range(20000):
        metropolis_sweep(lat, nbrs, q, beta)
        es.append(total_energy(lat, nbrs) / (L * L))
    e_mc = float(np.mean(es))
    assert abs(e_mc - e_exact) < 0.05
