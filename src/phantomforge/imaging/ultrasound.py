"""Simplified B-mode ultrasound phantom simulator and optional k-Wave wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class UltrasoundResult:
    """Simulated B-mode ultrasound image and acoustic quality metrics (SYNTHETIC)."""

    bmode_db: np.ndarray
    lesion_cnr: float
    displayed_lesion_depth_cm: float
    true_lesion_depth_cm: float
    speed_of_sound_m_s: float
    synthetic: bool = True


def simulate_bmode_phantom(
    *,
    freq_mhz: float = 5.0,
    attenuation_db_cm_mhz: float = 0.5,
    scatter_conc: float = 1.0,
    lesion_scatter_ratio: float = 0.2,
    speed_of_sound_m_s: float = 1540.0,
    tgc: bool = False,
    seed: int = 42,
    out_plot: Path | None = None,
) -> UltrasoundResult:
    """Simulate a 2D B-mode ultrasound slice with attenuation, speckle, and speed-of-sound shift.

    Scanners assume 1540 m/s; pure silicone (~1000 m/s) shifts displayed depth by ``1540 / c``.
    """
    w, h = 160, 160
    px_cm = 0.05  # 8.0 cm displayed depth
    true_lesion_depth_cm = 4.5
    rng = np.random.default_rng(seed)

    a_field = ndi.uniform_filter(rng.normal(0.0, 1.0, size=(h, w)), size=(3, 5)) * 2.2
    b_field = ndi.uniform_filter(rng.normal(0.0, 1.0, size=(h, w)), size=(3, 5)) * 2.2
    speckle = np.hypot(a_field, b_field)

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    displayed_depth = yy * px_cm
    true_depth = displayed_depth * (speed_of_sound_m_s / 1540.0)
    lateral_cm = (xx - w / 2.0) * px_cm

    in_lesion = (lateral_cm**2 + (true_depth - true_lesion_depth_cm) ** 2) <= 0.81
    in_bg_ring = (
        (~in_lesion)
        & ((lateral_cm**2 + (true_depth - true_lesion_depth_cm) ** 2) < 3.2)
        & (true_depth > 2.0)
    )

    atten_map = np.where(
        true_depth < 0.3, 1.0, np.where(true_depth < 1.2, 0.6, attenuation_db_cm_mhz)
    )
    scatter_map = np.where(true_depth < 0.3, 1.0, np.where(true_depth < 1.2, 0.4, scatter_conc))
    scatter_map = np.where(in_lesion, scatter_conc * lesion_scatter_ratio, scatter_map)

    cum_loss_db = np.cumsum(
        atten_map * freq_mhz * 2.0 * px_cm * (speed_of_sound_m_s / 1540.0), axis=0
    )
    amp = np.power(10.0, -cum_loss_db / 20.0)
    if tgc:
        amp = amp * np.power(10.0, 0.5 * freq_mhz * 2.0 * true_depth / 20.0)

    signal = np.sqrt(np.maximum(scatter_map, 1e-6)) * amp * speckle
    bmode_db = 20.0 * np.log10(signal + 1e-6)

    lesion_vals = bmode_db[in_lesion]
    bg_vals = bmode_db[in_bg_ring]
    denom = np.sqrt(0.5 * (np.var(lesion_vals) + np.var(bg_vals)))
    cnr = float(abs(np.mean(lesion_vals) - np.mean(bg_vals)) / max(denom, 1e-9))
    displayed_lesion_cm = float(true_lesion_depth_cm * 1540.0 / speed_of_sound_m_s)

    if out_plot is not None:
        fig, ax = plt.subplots(figsize=(4.6, 4.6))
        ax.imshow(
            np.clip((bmode_db + 50.0) / 55.0, 0.0, 1.0),
            cmap="gray",
            extent=[-4.0, 4.0, 8.0, 0.0],
        )
        ax.set_xlabel("Lateral (cm)")
        ax.set_ylabel("Displayed depth (cm, 1540 m/s assumed)")
        ax.set_title(
            f"B-Mode Phantom (c={speed_of_sound_m_s:.0f} m/s, CNR={cnr:.2f}, SYNTHETIC)"
        )
        fig.tight_layout()
        out_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_plot, dpi=160)
        plt.close(fig)

    return UltrasoundResult(
        bmode_db=bmode_db,
        lesion_cnr=cnr,
        displayed_lesion_depth_cm=displayed_lesion_cm,
        true_lesion_depth_cm=true_lesion_depth_cm,
        speed_of_sound_m_s=speed_of_sound_m_s,
        synthetic=True,
    )


def run_kwave_simulation(*_args: object, **_kwargs: object) -> None:
    """Optional wrapper around ``k-wave-python``; fails gracefully if not installed."""
    try:
        import kwave  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "k-wave-python is not installed. Use `simulate_bmode_phantom` for fast synthetic B-mode demos, "
            "or install k-wave-python (`pip install k-Wave-python`) in a dedicated acoustic environment."
        ) from exc
    raise NotImplementedError("Custom k-Wave grid execution is reserved for full-wave acoustic runs.")
