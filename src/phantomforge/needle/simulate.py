"""Domain-randomized needle-insertion force simulator (SYNTHETIC)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAYER_NAMES: tuple[str, ...] = ("skin", "fat", "liver", "tumour")
_BASE_LAYERS: tuple[tuple[str, float], ...] = (
    ("skin", 8.0),
    ("fat", 0.5),
    ("liver", 1.0),
    ("tumour", 3.5),
    ("liver", 1.0),
)
_BASE_EDGES_MM = np.array([0.0, 3.0, 12.0, 40.0, 50.0, 70.0], dtype=np.float64)


def simulate_trace(
    e_liver_kpa: float,
    diam_mm: float,
    rng: np.random.Generator,
    *,
    noise_std_n: float = 0.01,
    dx_mm: float = 0.25,
    depth_max_mm: float = 70.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a single multi-layer needle-insertion force-vs-depth trace (SYNTHETIC).

    Combines pre-puncture elastic ramp, sharp puncture release, and cumulative shaft friction
    with domain-randomized layer boundaries and lognormal tissue stiffness multipliers.
    """
    edges = _BASE_EDGES_MM.copy()
    edges[1:-1] += np.cumsum(rng.normal(0.0, 1.5, size=4)) * 0.5
    edges[1:-1] = np.sort(np.clip(edges[1:-1], 1.0, depth_max_mm - 2.0))

    mult = [m * float(rng.lognormal(0.0, 0.2)) for _, m in _BASE_LAYERS]
    depths = np.arange(0.0, depth_max_mm, dx_mm, dtype=np.float64)
    forces = np.zeros_like(depths)
    labels = np.zeros(len(depths), dtype=np.int64)

    friction = 0.0
    ramp_mm = 2.5
    for i, x in enumerate(depths):
        k = min(int(np.searchsorted(edges, x, side="right")) - 1, len(_BASE_LAYERS) - 1)
        e_i = e_liver_kpa * mult[k]
        s = float(x - edges[k])
        f_puncture = 0.045 * e_i * diam_mm
        friction += 0.004 * e_i * diam_mm * dx_mm
        if s < ramp_mm:
            peak = f_puncture * (s / ramp_mm) ** 2
        else:
            peak = f_puncture * 0.9 * float(np.exp(-(s - ramp_mm) / 0.5))
        forces[i] = max(0.0, friction + peak + float(rng.normal(0.0, noise_std_n)))
        labels[i] = LAYER_NAMES.index(_BASE_LAYERS[k][0])

    return depths, forces, labels


def generate_needle_dataset(
    n_traces: int,
    *,
    seed: int = 42,
    trace_id_offset: int = 0,
    dx_mm: float = 0.25,
    depth_max_mm: float = 70.0,
) -> pd.DataFrame:
    """Generate ``n_traces`` domain-randomized needle-insertion force traces (SYNTHETIC)."""
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    for idx in range(n_traces):
        e_kpa = float(rng.uniform(3.0, 30.0))
        diam = float(rng.uniform(0.5, 1.6))
        noise = float(rng.uniform(0.005, 0.03))
        depths, forces, labels = simulate_trace(
            e_kpa,
            diam,
            rng,
            noise_std_n=noise,
            dx_mm=dx_mm,
            depth_max_mm=depth_max_mm,
        )
        frames.append(
            pd.DataFrame(
                {
                    "trace_id": trace_id_offset + idx,
                    "depth_mm": depths,
                    "force_N": forces,
                    "layer": labels,
                    "E_liver_kpa": e_kpa,
                    "diam_mm": diam,
                    "synthetic": True,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def plot_needle_trace(df: pd.DataFrame, out_path: Path, *, trace_id: int | None = None) -> Path:
    """Plot force versus insertion depth for a single trace with explicit SYNTHETIC marking."""
    tid = int(df["trace_id"].iloc[0]) if trace_id is None else trace_id
    sub = df[df["trace_id"] == tid]
    is_syn = bool(sub["synthetic"].iloc[0]) if "synthetic" in sub.columns else True
    tag = "SYNTHETIC" if is_syn else "MEASURED"

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.plot(sub["depth_mm"], sub["force_N"], color="#1f7a8c", linewidth=1.8)
    ax.set_xlabel("Insertion depth (mm)")
    ax.set_ylabel("Axial force (N)")
    ax.set_title(f"Needle Insertion Force Trace (trace_id={tid}, {tag})")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
