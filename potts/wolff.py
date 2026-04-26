"""Single-cluster Wolff update (Numba JIT).

p_add = 1 - exp(-β J),J=1。caller 持有 stack (int32) 与 in_cluster (uint8) buffer。
in_cluster 用 uint8:numba @njit 下 bool ndarray 类型推断不稳。

RNG 同 metropolis.py:JIT 内部 np.random.*,全局状态由 caller seed。
"""
import numpy as np
from numba import njit


def wolff_step(
    lattice: np.ndarray,
    neighbors: np.ndarray,
    q: int,
    p_add: float,
    stack: np.ndarray,
    in_cluster: np.ndarray,
) -> int:
    """Build one Wolff cluster, flip to a uniform new value != seed value.
    Returns cluster size. Postcondition: in_cluster reset to all-zero.
    """
    assert lattice.dtype == np.int8
    assert lattice.ndim == 2 and lattice.shape[0] == lattice.shape[1]
    assert q >= 2
    assert 0.0 < p_add <= 1.0
    assert stack.dtype == np.int32
    assert in_cluster.dtype == np.uint8
    L = lattice.shape[0]
    n_sites = L * L
    assert stack.size >= n_sites
    assert in_cluster.size >= n_sites
    assert not in_cluster.any(), "in_cluster must be all-zero on entry"
    return _wolff_step_jit(lattice, neighbors, q, p_add, stack, in_cluster)


@njit(cache=True)
def _wolff_step_jit(lattice, neighbors, q, p_add, stack, in_cluster):
    L = lattice.shape[0]
    n_sites = L * L
    flat = lattice.ravel()

    seed_site = np.random.randint(0, n_sites)
    s_old = flat[seed_site]
    offset = np.random.randint(1, q)
    s_new = (s_old + offset) % q

    stack[0] = seed_site
    sp = 1
    in_cluster[seed_site] = 1
    cluster_size = 1

    while sp > 0:
        sp -= 1
        site = stack[sp]
        for d in range(4):
            nb = neighbors[site, d]
            if in_cluster[nb] == 0 and flat[nb] == s_old:
                if np.random.random() < p_add:
                    stack[sp] = nb
                    sp += 1
                    in_cluster[nb] = 1
                    cluster_size += 1

    # Single pass: flip cluster sites and reset in_cluster.
    # JIT 化后该 O(N) 扫成本极低,无需追踪 cluster 列表。
    for site in range(n_sites):
        if in_cluster[site]:
            flat[site] = s_new
            in_cluster[site] = 0

    return cluster_size
