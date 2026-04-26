"""Post-processing with jackknife errors.

m-based observables (susceptibility, binder_cumulant) take populations_trace 而非 m_trace,
内部统一调 order_parameter_from_populations 派生 m。RunResult 不持久化 m_trace。

注:当前 jackknife 是 O(N^2) 朴素实现。N ≲ 10^4 可用,N=10^5 需要换 O(N) 解析版
(对 mean-of-polynomial-of-mean 形式的 estimator 可用 leave-one-out 增量公式)。
"""
from typing import Callable
import numpy as np


def jackknife(samples: np.ndarray, func: Callable[[np.ndarray], float]) -> tuple[float, float]:
    """Leave-one-out jackknife. samples shape (N, ...), func returns scalar.
    Returns (full_estimate, jackknife_std_err)."""
    assert samples.ndim >= 1 and samples.shape[0] >= 2
    n = samples.shape[0]
    full = float(func(samples))
    loo = np.empty(n, dtype=np.float64)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask[i] = False
        loo[i] = func(samples[mask])
        mask[i] = True
    mean_loo = loo.mean()
    err = float(np.sqrt((n - 1) * np.mean((loo - mean_loo) ** 2)))
    return full, err


def order_parameter_from_populations(populations_trace: np.ndarray, q: int) -> np.ndarray:
    assert populations_trace.ndim == 2
    assert populations_trace.shape[1] == q
    rho_max = populations_trace.max(axis=1)
    return (q * rho_max - 1.0) / (q - 1)


def susceptibility(
    populations_trace: np.ndarray, q: int, L: int, beta: float
) -> tuple[float, float]:
    m = order_parameter_from_populations(populations_trace, q)
    norm = beta * L * L
    return jackknife(m, lambda x: norm * (np.mean(x ** 2) - np.mean(x) ** 2))


def specific_heat(e_trace: np.ndarray, L: int, beta: float) -> tuple[float, float]:
    norm = beta ** 2 * L * L
    return jackknife(e_trace, lambda x: norm * (np.mean(x ** 2) - np.mean(x) ** 2))


def binder_cumulant(populations_trace: np.ndarray, q: int) -> tuple[float, float]:
    m = order_parameter_from_populations(populations_trace, q)
    return jackknife(
        m, lambda x: 1.0 - np.mean(x ** 4) / (3.0 * np.mean(x ** 2) ** 2)
    )


def energy_histogram(e_trace: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (density, bin_edges). 用于一阶相变双峰诊断。"""
    counts, edges = np.histogram(e_trace, bins=n_bins, density=True)
    return counts, edges
