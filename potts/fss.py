"""Finite-size scaling: Binder crossings + 1/L extrapolation + data collapse.

约定:results_by_L 是 dict[int, list[RunResult]],每个 L 对应一组按 T 升序的
RunResult(同一 q,不同 T 的扫描结果)。
"""
from itertools import combinations
import numpy as np

from potts.run import RunResult
from potts.observables import (
    binder_cumulant,
    susceptibility,
    order_parameter_from_populations,
)


def _binder_curve(results: list[RunResult]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort by T, return (T, U_4, U_4_err) arrays."""
    sorted_results = sorted(results, key=lambda r: r.config.T)
    Ts = np.array([r.config.T for r in sorted_results])
    q = sorted_results[0].config.q
    Us, errs = [], []
    for r in sorted_results:
        U, err = binder_cumulant(r.populations_trace, q)
        Us.append(U)
        errs.append(err)
    return Ts, np.array(Us), np.array(errs)


def _interp_intersection(
    T1: np.ndarray, U1: np.ndarray, T2: np.ndarray, U2: np.ndarray
) -> tuple[float, float] | None:
    """Find T where two piecewise-linear curves cross.
    Both T1 == T2 expected (same temperature grid).
    Returns (T_cross, U_star) or None if no sign change in U1 - U2."""
    assert np.allclose(T1, T2), "Binder crossing requires identical T grids"
    diff = U1 - U2
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) == 0:
        return None
    # Use the first sign change (closest crossing).
    i = sign_changes[0]
    # Linear interpolation in T over [T[i], T[i+1]] where diff goes through 0.
    t = diff[i] / (diff[i] - diff[i + 1])
    T_cross = T1[i] + t * (T1[i + 1] - T1[i])
    U_star = U1[i] + t * (U1[i + 1] - U1[i])
    return float(T_cross), float(U_star)


def find_binder_crossings(
    results_by_L: dict[int, list[RunResult]],
) -> dict[tuple[int, int], tuple[float, float]]:
    """Pairwise (L_i, L_j), i < j, Binder 交点 (T_cross, U_star)。
    无交点的 pair 不写入 dict(由 caller 自行处理)。"""
    Ls = sorted(results_by_L.keys())
    curves = {L: _binder_curve(results_by_L[L]) for L in Ls}
    out: dict[tuple[int, int], tuple[float, float]] = {}
    for L_i, L_j in combinations(Ls, 2):
        T_i, U_i, _ = curves[L_i]
        T_j, U_j, _ = curves[L_j]
        cross = _interp_intersection(T_i, U_i, T_j, U_j)
        if cross is not None:
            out[(L_i, L_j)] = cross
    return out


def extrapolate_Tc(
    crossings: dict[tuple[int, int], tuple[float, float]],
) -> tuple[float, float]:
    """对 T_cross(L_min) vs 1/L_min 线性外推到 1/L → 0,返回 (T_c, std_err)。
    使用每对 (L_i, L_j) 的最小 L 作为 x = 1/L_min。"""
    if len(crossings) < 2:
        raise ValueError("need >= 2 crossings to extrapolate")
    xs, ys = [], []
    for (L_i, L_j), (T_cross, _) in crossings.items():
        xs.append(1.0 / min(L_i, L_j))
        ys.append(T_cross)
    xs = np.array(xs)
    ys = np.array(ys)
    # Linear fit y = a + b * x; T_c = a (intercept).
    coeffs, cov = np.polyfit(xs, ys, deg=1, cov=True)
    b, a = coeffs
    T_c = float(a)
    std_err = float(np.sqrt(cov[1, 1]))
    return T_c, std_err


def data_collapse(
    results_by_L: dict[int, list[RunResult]],
    T_c: float,
    nu: float,
    exponent_ratio: float,
    observable: str,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return rescaled (x, y) per L for visual collapse quality.
    observable="m":   y = m * L^(beta/nu),   exponent_ratio = beta/nu
    observable="chi": y = chi * L^(-gamma/nu), exponent_ratio = gamma/nu
    x 一律 (T - T_c) * L^(1/nu)。"""
    assert observable in ("m", "chi")
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for L, results in results_by_L.items():
        sorted_results = sorted(results, key=lambda r: r.config.T)
        q = sorted_results[0].config.q
        Ts = np.array([r.config.T for r in sorted_results])
        x = (Ts - T_c) * (L ** (1.0 / nu))
        if observable == "m":
            ys = []
            for r in sorted_results:
                m = order_parameter_from_populations(r.populations_trace, q)
                ys.append(m.mean())
            y = np.array(ys) * (L ** exponent_ratio)
        else:
            ys = []
            for r in sorted_results:
                beta = 1.0 / r.config.T
                chi, _ = susceptibility(r.populations_trace, q, L, beta)
                ys.append(chi)
            y = np.array(ys) * (L ** (-exponent_ratio))
        out[L] = (x, y)
    return out
