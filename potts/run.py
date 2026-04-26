"""Single-point sampling driver. RunConfig + seed determines RunResult.

run_single 是项目核心契约:确定性、可复现、单一职责。Rust 版要复刻的就是这个函数。
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np

from potts.lattice import make_lattice, neighbor_table
from potts.energy import total_energy, state_populations
from potts.metropolis import metropolis_sweep
from potts.wolff import wolff_step


@dataclass(frozen=True)
class RunConfig:
    L: int
    q: int
    T: float
    n_thermal: int       # discarded units before measurement
    n_measure: int       # measured units (definition see "step" note in design.md)
    measure_every: int   # decorrelation interval in steps
    algorithm: str       # "metropolis" | "wolff"
    seed: int
    init: str = "random"  # "random" | "cold" (cold = all spins 0)


@dataclass
class RunResult:
    config: RunConfig
    energy_trace: np.ndarray         # shape (n_samples,), per-site energy
    populations_trace: np.ndarray    # shape (n_samples, q), state fractions
    cluster_sizes: Optional[np.ndarray]  # int32, Wolff only
    final_config: np.ndarray         # shape (L, L)


def run_single(config: RunConfig) -> RunResult:
    assert config.algorithm in ("metropolis", "wolff"), config.algorithm
    assert config.init in ("random", "cold"), config.init
    assert config.L >= 2
    assert 2 <= config.q < 128
    assert config.T > 0
    assert config.n_thermal >= 0
    assert config.n_measure >= 1
    assert config.measure_every >= 1

    # 两套 RNG, 顺序固定保证可复现:
    #   1) np.random.default_rng(seed) 给 lattice init (在 sweeps 之前消费)
    #   2) np.random.seed(seed) 给 JIT kernels 内部的 np.random.* 调用
    rng = np.random.default_rng(config.seed)
    if config.init == "random":
        lattice = make_lattice(config.L, config.q, rng)
    else:
        lattice = np.zeros((config.L, config.L), dtype=np.int8)
    np.random.seed(config.seed)

    neighbors = neighbor_table(config.L)
    beta = 1.0 / config.T
    n_sites = config.L * config.L

    if config.algorithm == "metropolis":
        def step():
            return metropolis_sweep(lattice, neighbors, config.q, beta)
        cluster_buf: Optional[list[int]] = None
    else:
        p_add = 1.0 - np.exp(-beta)
        stack = np.empty(n_sites, dtype=np.int32)
        in_cluster = np.zeros(n_sites, dtype=np.uint8)

        def step():
            return wolff_step(lattice, neighbors, config.q, p_add, stack, in_cluster)
        cluster_buf = []

    for _ in range(config.n_thermal):
        step()

    n_samples = config.n_measure // config.measure_every
    assert n_samples >= 1, "n_measure must be >= measure_every"
    energy_trace = np.empty(n_samples, dtype=np.float64)
    populations_trace = np.empty((n_samples, config.q), dtype=np.float64)

    sample_idx = 0
    for k in range(config.n_measure):
        result = step()
        if cluster_buf is not None:
            cluster_buf.append(result)
        if k % config.measure_every == 0:
            energy_trace[sample_idx] = total_energy(lattice, neighbors) / n_sites
            populations_trace[sample_idx] = state_populations(lattice, config.q)
            sample_idx += 1

    cluster_sizes = (
        np.asarray(cluster_buf, dtype=np.int32) if cluster_buf is not None else None
    )
    return RunResult(
        config=config,
        energy_trace=energy_trace,
        populations_trace=populations_trace,
        cluster_sizes=cluster_sizes,
        final_config=lattice.copy(),
    )
