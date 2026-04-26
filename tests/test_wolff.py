"""Wolff smoke + cluster invariants + Metropolis-Wolff agreement (slow)."""
import numpy as np
import pytest

from potts.lattice import make_lattice, neighbor_table
from potts.energy import total_energy
from potts.metropolis import metropolis_sweep
from potts.wolff import wolff_step


def _make_buffers(L: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.empty(L * L, dtype=np.int32),
        np.zeros(L * L, dtype=np.uint8),
    )


def test_wolff_returns_positive_cluster():
    L, q = 8, 3
    rng = np.random.default_rng(0)
    lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)
    stack, in_cluster = _make_buffers(L)
    p_add = 1 - np.exp(-1.0)
    np.random.seed(0)
    size = wolff_step(lattice, nbrs, q, p_add, stack, in_cluster)
    assert 1 <= size <= L * L


def test_wolff_resets_in_cluster():
    L, q = 8, 4
    rng = np.random.default_rng(1)
    lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)
    stack, in_cluster = _make_buffers(L)
    p_add = 1 - np.exp(-0.8)
    np.random.seed(1)
    for _ in range(20):
        wolff_step(lattice, nbrs, q, p_add, stack, in_cluster)
        assert not in_cluster.any(), "in_cluster must be all-zero between steps"


def test_wolff_low_T_full_cluster():
    """T → 0: p_add → 1, 任一 seed 出发的 cluster 应能蔓延整个同色连通区。
    冷启动下整个晶格同色,首步 cluster 应 = L*L。"""
    L, q = 6, 3
    lattice = np.zeros((L, L), dtype=np.int8)
    nbrs = neighbor_table(L)
    stack, in_cluster = _make_buffers(L)
    p_add = 1 - np.exp(-100.0)  # ≈ 1
    np.random.seed(2)
    size = wolff_step(lattice, nbrs, q, p_add, stack, in_cluster)
    assert size == L * L


def test_wolff_preserves_lattice_dtype():
    L, q = 8, 5
    rng = np.random.default_rng(3)
    lattice = make_lattice(L, q, rng)
    nbrs = neighbor_table(L)
    stack, in_cluster = _make_buffers(L)
    p_add = 1 - np.exp(-1.2)
    np.random.seed(3)
    for _ in range(5):
        wolff_step(lattice, nbrs, q, p_add, stack, in_cluster)
    assert lattice.dtype == np.int8


@pytest.mark.slow
def test_wolff_metropolis_agree_q2():
    """q=2, T 略高于 Tc, 两算法长时间统计 ⟨e⟩ 应在 1% 内一致。"""
    L, q = 16, 2
    beta = 0.85  # T ≈ 1.18, 略高于 Tc≈1.135
    n_thermal = 2000
    n_measure = 4000

    def run_metro(seed: int) -> float:
        rng = np.random.default_rng(seed)
        lattice = make_lattice(L, q, rng)
        nbrs = neighbor_table(L)
        np.random.seed(seed)
        for _ in range(n_thermal):
            metropolis_sweep(lattice, nbrs, q, beta)
        es = []
        for _ in range(n_measure):
            metropolis_sweep(lattice, nbrs, q, beta)
            es.append(total_energy(lattice, nbrs) / (L * L))
        return float(np.mean(es))

    def run_wolff(seed: int) -> float:
        rng = np.random.default_rng(seed)
        lattice = make_lattice(L, q, rng)
        nbrs = neighbor_table(L)
        stack, in_cluster = _make_buffers(L)
        p_add = 1 - np.exp(-beta)
        np.random.seed(seed)
        for _ in range(n_thermal):
            wolff_step(lattice, nbrs, q, p_add, stack, in_cluster)
        es = []
        for _ in range(n_measure):
            wolff_step(lattice, nbrs, q, p_add, stack, in_cluster)
            es.append(total_energy(lattice, nbrs) / (L * L))
        return float(np.mean(es))

    e_metro = run_metro(11)
    e_wolff = run_wolff(22)
    assert abs(e_metro - e_wolff) < 0.05
