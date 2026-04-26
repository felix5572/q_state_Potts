"""Metropolis smoke + high/low T limits.

注:q=2 Tc 复现 (T_c ≈ 1.1346 处 ⟨e⟩ ≈ -1.7071, design.md A.6) 是分钟级
integration test,标记 @pytest.mark.slow,默认跳过。
"""
import numpy as np
import pytest

from potts.lattice import make_lattice, neighbor_table
from potts.energy import total_energy, state_populations
from potts.metropolis import metropolis_sweep


def test_metropolis_returns_sane():
    L, q = 8, 3
    rng = np.random.default_rng(0)
    lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)
    np.random.seed(0)
    n_acc, dE = metropolis_sweep(lattice, nbrs, q, beta=1.0)
    assert 0 <= n_acc <= L * L
    assert isinstance(dE, float)


def test_metropolis_high_T_limit():
    """β → 0: 接受率应接近 (q-1)/q (新值 != 旧值的概率, ΔE 大多接受)。"""
    L, q = 16, 4
    rng = np.random.default_rng(1)
    lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)
    np.random.seed(1)
    total_acc = 0
    n_sweeps = 50
    for _ in range(n_sweeps):
        n_acc, _ = metropolis_sweep(lattice, nbrs, q, beta=1e-6)
        total_acc += n_acc
    rate = total_acc / (n_sweeps * L * L)
    # β≈0 时几乎所有翻转被接受
    assert rate > 0.9


def test_metropolis_low_T_drives_order():
    """β → ∞ (T → 0):足够多步后 rho_max → 1。Metropolis 在低温有 metastable
    多畴卡死风险,这里 cold-start 避开,只检验从有序态出发不被随机扰动破坏。"""
    L, q = 8, 3
    lattice = np.zeros((L, L), dtype=np.int8)  # cold start
    nbrs = neighbor_table(L)
    np.random.seed(2)
    for _ in range(500):
        metropolis_sweep(lattice, nbrs, q, beta=10.0)
    rho = state_populations(lattice, q)
    assert rho.max() > 0.95


@pytest.mark.slow
@pytest.mark.parametrize("q,e_c_baxter", [
    (2, -(1 + 1 / np.sqrt(2))),  # ≈ -1.7071
    (3, -(1 + 1 / np.sqrt(3))),  # ≈ -1.5774
    (4, -1.5),                    # = -(1 + 1/2)
])
def test_critical_energy_continuous_q(q, e_c_baxter):
    """Baxter exact e_c = -(1 + 1/√q) at T_c = 1/ln(1+√q),适用于 q ≤ 4 (continuous)。
    q ≥ 5 一阶相变,e_c 的 Baxter 公式语义不同(分 ordered/disordered branch),
    本 test 不覆盖,留 q=10 latent heat 在 fss/直方图阶段做。"""
    L = 32
    T_c = 1.0 / np.log(1.0 + np.sqrt(q))
    beta = 1.0 / T_c
    rng = np.random.default_rng(7 + q)
    lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)
    np.random.seed(7 + q)
    for _ in range(2000):
        metropolis_sweep(lattice, nbrs, q, beta)
    e_samples = []
    for _ in range(5000):
        metropolis_sweep(lattice, nbrs, q, beta)
        e_samples.append(total_energy(lattice, nbrs) / (L * L))
    e_mean = float(np.mean(e_samples))
    # Tolerance 0.15 容忍 Metropolis L=32 临界慢化 + 短统计 + q=4 对数修正。
    # 严格临界指数提取在 FSS 阶段做。
    assert abs(e_mean - e_c_baxter) < 0.15, (
        f"q={q}: MC ⟨e⟩={e_mean:.4f} vs Baxter e_c={e_c_baxter:.4f}"
    )
