"""Single-spin Metropolis sweep (Numba JIT).

Proposal: 新值 = (s_old + offset) % q,offset 均匀采自 {1,...,q-1}。
此提案分布对称,detailed balance 用标准 acceptance min(1, exp(-β ΔE))。
ΔE 取整数值 ∈ [-4, 4],预算 boltz[k] = exp(-β k), k ∈ {0..4}。

RNG 约定 (Numba 兼容):JIT 内部使用 np.random.* module 函数,全局状态由
caller (run_single) 通过 np.random.seed(seed) 设定。同 seed → 同 trace。
"""
import numpy as np
from numba import njit


def metropolis_sweep(
    lattice: np.ndarray,
    neighbors: np.ndarray,
    q: int,
    beta: float,
) -> tuple[int, float]:
    """One sweep = L*L proposed flips. Returns (n_accepted, total_dE).

    Caller responsibility:
    - 通过 np.random.seed(seed) 显式设定 RNG 状态 (一次,run 入口)
    - 维护 running E,每步 E += dE;周期性与 energy.total_energy() 对账
    """
    assert lattice.dtype == np.int8
    assert lattice.ndim == 2 and lattice.shape[0] == lattice.shape[1]
    assert q >= 2
    assert beta > 0
    return _metropolis_sweep_jit(lattice, neighbors, q, beta)


@njit(cache=True)
def _metropolis_sweep_jit(lattice, neighbors, q, beta):
    L = lattice.shape[0]
    flat = lattice.ravel()
    n_sites = L * L

    boltz = np.exp(-beta * np.arange(5).astype(np.float64))

    n_accepted = 0
    total_dE = 0
    for _ in range(n_sites):
        site = np.random.randint(0, n_sites)
        s_old = flat[site]
        offset = np.random.randint(1, q)
        s_new = (s_old + offset) % q

        n_old = 0
        n_new = 0
        for d in range(4):
            nb_val = flat[neighbors[site, d]]
            if nb_val == s_old:
                n_old += 1
            if nb_val == s_new:
                n_new += 1
        dE = n_old - n_new

        if dE <= 0 or np.random.random() < boltz[dE]:
            flat[site] = s_new
            n_accepted += 1
            total_dE += dE

    return n_accepted, float(total_dE)
