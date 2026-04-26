"""Figure generation. 4 张交付图 (plan.md Section 6)。

每个 plot_* 函数:
- 接收 results_by_L (dict[int, list[RunResult]]) 或类似,内部完成观测量计算
- 生成 matplotlib Figure,落盘 save_path
- 不调 plt.show() (脚本/批量友好)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无 display 也能跑
import matplotlib.pyplot as plt

from potts.run import RunResult
from potts.observables import (
    binder_cumulant,
    susceptibility,
    specific_heat,
    energy_histogram,
)


def _binder_curve(results: list[RunResult]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sorted_results = sorted(results, key=lambda r: r.config.T)
    q = sorted_results[0].config.q
    Ts = np.array([r.config.T for r in sorted_results])
    Us, errs = [], []
    for r in sorted_results:
        U, err = binder_cumulant(r.populations_trace, q)
        Us.append(U)
        errs.append(err)
    return Ts, np.array(Us), np.array(errs)


def plot_binder_crossing(
    results_by_L: dict[int, list[RunResult]],
    T_c_exact: float,
    save_path: Path,
    show_ising_universal_line: bool = False,
) -> None:
    """show_ising_universal_line: 仅当 q=2 时画 U*≈0.61 红线 (2D Ising 普适值)。
    其他 q 值有不同的普适值或一阶时不普适,默认不画避免误导。"""
    fig, ax = plt.subplots(figsize=(7, 5))
    Ls = sorted(results_by_L.keys())
    for L in Ls:
        T, U, err = _binder_curve(results_by_L[L])
        ax.errorbar(T, U, yerr=err, label=f"L={L}", marker="o", capsize=3)
    ax.axvline(T_c_exact, color="k", ls="--", alpha=0.5, label=f"$T_c$ exact = {T_c_exact:.4f}")
    if show_ising_universal_line:
        ax.axhline(0.611, color="r", ls=":", alpha=0.5,
                   label="$U^* \\approx 0.611$ (2D Ising universal)")
    ax.set_xlabel("$T$")
    ax.set_ylabel("$U_4 = 1 - \\langle m^4 \\rangle / (3 \\langle m^2 \\rangle^2)$")
    q = next(iter(results_by_L.values()))[0].config.q
    ax.set_title(f"Binder cumulant crossing, q={q}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_Tc_vs_q(
    numerical: dict[int, tuple[float, float]],
    save_path: Path,
) -> None:
    """numerical: {q: (T_c_estimate, std_err)}."""
    qs = np.array(sorted(numerical.keys()))
    T_num = np.array([numerical[q][0] for q in qs])
    T_err = np.array([numerical[q][1] for q in qs])
    q_dense = np.linspace(qs.min(), qs.max(), 200)
    T_exact = 1.0 / np.log(1.0 + np.sqrt(q_dense))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(q_dense, T_exact, "k-", label="$T_c = 1/\\ln(1+\\sqrt{q})$ (Wu 1982)")
    ax.errorbar(qs, T_num, yerr=T_err, fmt="o", color="C3", capsize=4, label="MC (Binder crossing extrapolation)")
    ax.set_xlabel("$q$")
    ax.set_ylabel("$T_c$")
    ax.set_title("Critical temperature vs $q$ (Potts convention)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_energy_histograms(
    results_by_q_at_Tc: dict[int, list[RunResult]],
    save_path: Path,
    n_bins: int = 60,
) -> None:
    """results_by_q_at_Tc: {q: [results]} (results 可能多个 init 来源,合并)。"""
    fig, axes = plt.subplots(1, len(results_by_q_at_Tc), figsize=(6 * len(results_by_q_at_Tc), 4), squeeze=False)
    for ax, (q, results) in zip(axes[0], sorted(results_by_q_at_Tc.items())):
        all_e = np.concatenate([r.energy_trace for r in results])
        density, edges = energy_histogram(all_e, n_bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(centers, density, drawstyle="steps-mid")
        L = results[0].config.L
        ax.set_xlabel("$e$ (per site)")
        ax.set_ylabel("$P(e)$")
        ax.set_title(f"q={q}, L={L}, T near $T_c$")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_data_collapse(
    collapse_data: dict[int, tuple[np.ndarray, np.ndarray]],
    nu: float,
    exponent_ratio: float,
    observable: str,
    save_path: Path,
    T_c: float | None = None,
    q: int | None = None,
) -> None:
    """collapse_data: {L: (x_rescaled, y_rescaled)}. 视觉判断 collapse 质量。"""
    fig, ax = plt.subplots(figsize=(7, 5))
    for L in sorted(collapse_data.keys()):
        x, y = collapse_data[L]
        ax.plot(x, y, marker="o", label=f"L={L}")
    ax.set_xlabel(f"$(T - T_c) \\, L^{{1/\\nu}}$, $\\nu={nu}$")
    if observable == "m":
        ax.set_ylabel(f"$m \\, L^{{\\beta/\\nu}}$, $\\beta/\\nu={exponent_ratio}$")
    else:
        ax.set_ylabel(f"$\\chi \\, L^{{-\\gamma/\\nu}}$, $\\gamma/\\nu={exponent_ratio}$")
    title = f"Data collapse: {observable}"
    if q is not None:
        title += f", q={q}"
    if T_c is not None:
        title += f", $T_c={T_c:.4f}$"
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_specific_heat_scaling(
    results_by_q_by_L: dict[int, dict[int, list[RunResult]]],
    save_path: Path,
) -> None:
    """results_by_q_by_L[q][L] = [results across T]. Plots C_max(L) vs L log-log per q."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for q, results_by_L in sorted(results_by_q_by_L.items()):
        Ls = sorted(results_by_L.keys())
        C_max = []
        for L in Ls:
            results = results_by_L[L]
            C_vals = []
            for r in results:
                beta = 1.0 / r.config.T
                C, _ = specific_heat(r.energy_trace, L, beta)
                C_vals.append(C)
            C_max.append(max(C_vals))
        ax.plot(Ls, C_max, marker="o", label=f"q={q}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$L$")
    ax.set_ylabel("$C_{\\max}$")
    ax.set_title("Specific heat peak scaling: 2nd-order (power law) vs 1st-order ($\\propto L^d$)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
