"""Temperature and size scans with multiprocessing.

数据落盘约定 (.npz schema, per (L, q, T) point):
- L, q, T, n_thermal, n_measure, measure_every, algorithm, seed, init: scalars
- energy_trace:        float64 (n_samples,)
- populations_trace:   float64 (n_samples, q)
- cluster_sizes:       int32   (n_measure,) or empty array if metropolis
- final_config:        int8    (L, L)

文件名: output_dir / L{L}_q{q}_T{T:.4f}.npz
"""
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Optional
import numpy as np

from potts.run import RunConfig, RunResult, run_single


def save_result(result: RunResult, path: Path) -> None:
    cfg = asdict(result.config)
    cluster = (
        result.cluster_sizes
        if result.cluster_sizes is not None
        else np.empty(0, dtype=np.int32)
    )
    np.savez_compressed(
        path,
        energy_trace=result.energy_trace,
        populations_trace=result.populations_trace,
        cluster_sizes=cluster,
        final_config=result.final_config,
        **cfg,
    )


def load_result(path: Path) -> RunResult:
    data = np.load(path, allow_pickle=False)
    config = RunConfig(
        L=int(data["L"]),
        q=int(data["q"]),
        T=float(data["T"]),
        n_thermal=int(data["n_thermal"]),
        n_measure=int(data["n_measure"]),
        measure_every=int(data["measure_every"]),
        algorithm=str(data["algorithm"]),
        seed=int(data["seed"]),
        init=str(data["init"]),
    )
    cluster_arr = data["cluster_sizes"]
    cluster = cluster_arr if cluster_arr.size > 0 else None
    return RunResult(
        config=config,
        energy_trace=data["energy_trace"],
        populations_trace=data["populations_trace"],
        cluster_sizes=cluster,
        final_config=data["final_config"],
    )


def _run_and_save(args: tuple[RunConfig, Path]) -> Path:
    config, path = args
    if path.exists():
        return path  # idempotent: skip if already done
    result = run_single(config)
    save_result(result, path)
    return path


def _config_path(output_dir: Path, config: RunConfig) -> Path:
    return output_dir / f"L{config.L}_q{config.q}_T{config.T:.4f}.npz"


def temperature_scan(
    L: int,
    q: int,
    temperatures: np.ndarray,
    n_thermal: int,
    n_measure: int,
    measure_every: int,
    algorithm: str,
    base_seed: int,
    output_dir: Path,
    init: str = "random",
    n_workers: int = 1,
) -> list[Path]:
    """For each T in temperatures, run_single and save .npz. Idempotent: skip
    files that already exist. Returns list of output paths (in T order)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, T in enumerate(temperatures):
        config = RunConfig(
            L=L, q=q, T=float(T),
            n_thermal=n_thermal, n_measure=n_measure, measure_every=measure_every,
            algorithm=algorithm, seed=base_seed + i, init=init,
        )
        jobs.append((config, _config_path(output_dir, config)))

    if n_workers <= 1:
        return [_run_and_save(j) for j in jobs]
    with Pool(n_workers) as pool:
        return list(pool.imap_unordered(_run_and_save, jobs))


def fss_scan(
    Ls: list[int],
    q: int,
    temperatures: np.ndarray,
    n_thermal: int,
    n_measure: int,
    measure_every: int,
    algorithm: str,
    base_seed: int,
    output_dir: Path,
    init: str = "random",
    n_workers: int = 1,
) -> dict[int, list[Path]]:
    """Wrapper: temperature_scan for each L, jobs flattened across (L, T) for
    better load balance under multiprocessing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    paths_by_L: dict[int, list[Path]] = {L: [] for L in Ls}
    for L in Ls:
        for i, T in enumerate(temperatures):
            config = RunConfig(
                L=L, q=q, T=float(T),
                n_thermal=n_thermal, n_measure=n_measure, measure_every=measure_every,
                algorithm=algorithm, seed=base_seed + i + 100000 * L, init=init,
            )
            path = _config_path(output_dir, config)
            jobs.append((config, path))
            paths_by_L[L].append(path)

    if n_workers <= 1:
        for j in jobs:
            _run_and_save(j)
    else:
        with Pool(n_workers) as pool:
            for _ in pool.imap_unordered(_run_and_save, jobs):
                pass
    return paths_by_L


def temperature_grid_around(T_c: float, n_points: int = 12, half_width: float = 0.10) -> np.ndarray:
    """T_c × [1 - half_width, 1 + half_width] 上 n_points 点等距网格,
    用于 Binder 交点定位与 C(T) 峰值扫描。"""
    return T_c * np.linspace(1 - half_width, 1 + half_width, n_points)


def critical_T(q: int) -> float:
    """Wu 1982 exact: T_c = 1/ln(1+√q), Potts convention J=1。"""
    return 1.0 / np.log(1.0 + np.sqrt(q))
