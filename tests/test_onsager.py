"""Onsager 闭式 q=2 per-site 能量 vs MC,在多个 T 点对照(非临界点,避开慢化)。

推导(design.md A.0):
- Ising convention: H_I = -J_I ∑σσ, J_I=1, σ∈{±1}
- Potts q=2 convention: H_P = -J_P ∑δ, J_P=1, s∈{0,1}
- 等价关系: σ_iσ_j = 2δ - 1 ⇒ K_P ≡ β_P J_P = 2 K_I = 2 β_I J_I
  即 T_P = T_I / 2
- 能量换算: u_I = 2(1 - n_b),u_P = -n_b ⇒ u_P(T_P) = u_I(T_I = 2 T_P) / 2 - 1

Onsager u_I(K) (Onsager 1944):
  u_I = -coth(2K) [1 + (2/π) (2 tanh²(2K) - 1) K(k)]
  k = 2 sinh(2K) / cosh²(2K),  K(k) = complete elliptic integral, 1st kind
注:scipy.special.ellipk 接 m = k²。
"""
import numpy as np
import pytest
from scipy.special import ellipk

from potts.lattice import make_lattice, neighbor_table
from potts.energy import total_energy
from potts.metropolis import metropolis_sweep


def onsager_u_I(T_I: float) -> float:
    """Per-site internal energy of 2D Ising (J_I=1) at temperature T_I."""
    K = 1.0 / T_I
    sinh2K = np.sinh(2 * K)
    cosh2K = np.cosh(2 * K)
    tanh2K = np.tanh(2 * K)
    k = 2 * sinh2K / cosh2K**2
    K_int = ellipk(k**2)
    return -1.0 / tanh2K * (1.0 + (2.0 / np.pi) * (2.0 * tanh2K**2 - 1.0) * K_int)


def onsager_u_P(T_P: float) -> float:
    """Convert to Potts convention (J_P=1): u_P(T_P) = u_I(2 T_P) / 2 - 1."""
    return onsager_u_I(2.0 * T_P) / 2.0 - 1.0


def test_onsager_critical_value():
    """Sanity: at T_P = T_c, u_P should equal Baxter e_c = -(1+1/√2)。
    formula 在 T_c 处 0×∞,scipy ellipk(1) = inf,故避开正好 T_c,取临界附近。"""
    T_c = 1.0 / np.log(1 + np.sqrt(2))
    # 略离临界,避开 ellipk(1) 数值奇异
    u_above = onsager_u_P(T_c * 1.001)
    u_below = onsager_u_P(T_c * 0.999)
    e_baxter = -(1 + 1 / np.sqrt(2))
    # T_c 邻域 ⟨e⟩ 应包夹 Baxter 值
    assert min(u_above, u_below) - 0.02 <= e_baxter <= max(u_above, u_below) + 0.02


@pytest.mark.slow
@pytest.mark.parametrize("T_P", [0.5, 1.5, 2.0])
def test_onsager_q2_energy_at_T(T_P):
    """MC ⟨e⟩ at q=2 vs Onsager 闭式,T 远离 T_c 避开临界慢化。
    T_P=0.5: deep ordered, T=1.5: weakly disordered, T=2.0: well disordered。"""
    L, q = 32, 2
    beta = 1.0 / T_P
    u_exact = onsager_u_P(T_P)

    seed = 1000 + int(T_P * 100)
    rng = np.random.default_rng(seed)
    init_cold = T_P < 1.0
    if init_cold:
        lattice = np.zeros((L, L), dtype=np.int8)
    else:
        lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)

    np.random.seed(seed)
    for _ in range(3000):
        metropolis_sweep(lattice, nbrs, q, beta)
    es = []
    for _ in range(10000):
        metropolis_sweep(lattice, nbrs, q, beta)
        es.append(total_energy(lattice, nbrs) / (L * L))
    e_mc = float(np.mean(es))
    # 远离临界点,容忍 0.03 (statistical error from N=10^4)
    assert abs(e_mc - u_exact) < 0.03, (
        f"T_P={T_P}: MC ⟨e⟩={e_mc:.4f} vs Onsager u_P={u_exact:.4f}"
    )
