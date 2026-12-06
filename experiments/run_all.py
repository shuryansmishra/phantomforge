"""Regenerate every table and figure for PhantomForge paper/paper.md from reproducible scripts.

All synthetic datasets are explicitly marked synthetic=True in CSV outputs and plot titles.
Real LiTS metrics (if generated via experiments/train_lits_colab.py) are merged automatically
into Table 1 without ever mixing synthetic and measured rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phantomforge.config import load_config
from phantomforge.imaging.ultrasound import simulate_bmode_phantom
from phantomforge.io import generate_synthetic_ct, window_hu
from phantomforge.materials.fit import (
    compare_hyperelastic_models,
    generate_synthetic_stress_strain,
    plot_hyperelastic_fits,
)
from phantomforge.materials.recipe_gp import (
    benchmark_bo_vs_random,
    fit_recipe_gp,
    synthetic_hidden_lab_modulus,
)
from phantomforge.mesh import mask_to_mesh
from phantomforge.mold import generate_two_part_mold
from phantomforge.needle.classify import train_and_evaluate
from phantomforge.needle.simulate import generate_needle_dataset, plot_needle_trace
from phantomforge.segment.classical import segment_classical
from phantomforge.segment.metrics import dice_3d, hd95_mm


def _draw_pipeline_figure(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.5))
    ax.axis("off")
    stages = [
        ("1. CT I/O", "NIfTI/DICOM\n1.5 mm iso"),
        ("2. Segment", "Classical / U-Net\nTotalSegmentator"),
        ("3. STL Mesh", "Marching cubes\nTaubin smooth"),
        ("4. 2-Part Mold", "OpenCASCADE\nSprue/vents/pins"),
        ("5. Materials", "Hyperelastic fit\nGP recipe BO"),
        ("6. Validation", "Needle ML +\nUS SoS shift"),
    ]
    xs = np.linspace(0.08, 0.92, len(stages))
    for i, ((title, sub), x) in enumerate(zip(stages, xs, strict=True)):
        ax.text(
            x,
            0.52,
            f"{title}\n{sub}",
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": "#eef5f7", "edgecolor": "#1f7a8c", "lw": 1.5},
        )
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.065, 0.52),
                xytext=(x + 0.065, 0.52),
                arrowprops={"arrowstyle": "->", "color": "#1f7a8c", "lw": 1.8},
            )
    ax.set_title("PhantomForge End-to-End Pipeline", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    paper_dir = ROOT / "paper"
    fig_dir = paper_dir / "figures"
    res_dir = paper_dir / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    _draw_pipeline_figure(fig_dir / "pipeline_overview.png")

    # 1. Synthetic CT Segmentation across noise levels + Mesh + Mold
    seg_rows: list[dict[str, object]] = []
    mesh_mold_rows: list[dict[str, object]] = []
    for noise_hu in (2.0, 8.0, 20.0, 35.0):
        ct, gt = generate_synthetic_ct(shape=(80, 80, 56), spacing_mm=(1.5, 1.5, 1.5), noise_std_hu=noise_hu, seed=seed)
        pred = segment_classical(ct.data, hu_low=45.0, hu_high=95.0, smooth_sigma=1.0, closing_radius=2)
        seg_rows.append(
            {
                "dataset": f"synthetic_ct_noise_{noise_hu:.0f}HU",
                "method": "classical_hu",
                "dice3d": round(dice_3d(pred, gt.data), 4),
                "hd95_mm": round(hd95_mm(pred, gt.data, ct.spacing_mm), 4),
                "synthetic": True,
            }
        )
        if noise_hu == 8.0:
            z = ct.data.shape[2] // 2
            fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4))
            for axis, ttl, ov in zip(ax, ["CT slice (SYNTHETIC)", "Ground Truth", "Classical Mask"], [None, gt.data, pred], strict=True):
                axis.imshow(np.rot90(window_hu(ct.data[:, :, z])), cmap="gray")
                if ov is not None:
                    axis.imshow(np.rot90(ov[:, :, z]), alpha=0.45, cmap="cool")
                axis.set_title(ttl)
                axis.axis("off")
            fig.suptitle("Synthetic CT Segmentation (SYNTHETIC)")
            fig.tight_layout()
            fig.savefig(fig_dir / "ct_seg_synthetic.png", dpi=160)
            plt.close(fig)

            stl_tmp = res_dir / "tmp_liver_70.stl"
            m_rep = mask_to_mesh(pred, ct.spacing_mm, out_path=stl_tmp, scale=0.7)
            mold_rep = generate_two_part_mold(stl_tmp, res_dir / "tmp_molds", wall_margin_mm=12.0)
            mesh_mold_rows.append(
                {
                    "scale": 0.7,
                    "mesh_watertight": m_rep.is_watertight,
                    "mesh_faces": m_rep.faces,
                    "mesh_vol_ml": round(m_rep.mesh_volume_ml, 3),
                    "mesh_err_pct": round(m_rep.volume_error_pct, 3),
                    "mold_cavity_ml": round(mold_rep.cavity_volume_ml, 3),
                    "mold_cavity_err_pct": round(mold_rep.cavity_error_pct, 3),
                    "top_watertight": mold_rep.top_watertight,
                    "bottom_watertight": mold_rep.bottom_watertight,
                    "synthetic": True,
                }
            )
            # Clean temporary STL outputs from paper/results
            stl_tmp.unlink(missing_ok=True)
            for p in (res_dir / "tmp_molds").glob("*"):
                p.unlink()
            (res_dir / "tmp_molds").rmdir()

    # Check if real LiTS / MSD clinical CT results exist under runs/
    real_cases = sorted(
        list((ROOT / "runs").rglob("lits_val_cases.csv"))
        + list((ROOT / "runs").rglob("msd_val_cases.csv"))
    )
    if real_cases:
        cases_df = pd.read_csv(real_cases[-1])
        cases_df["synthetic"] = False
        cases_df.to_csv(res_dir / "table1b_lits_real_cases.csv", index=False)
        agg = (
            cases_df.groupby("method", as_index=False)
            .agg(
                n_val_cases=("case", "nunique"),
                dice3d_mean=("dice3d", "mean"),
                dice3d_std=("dice3d", "std"),
                hd95_mm_mean=("hd95_mm", "mean"),
                hd95_mm_std=("hd95_mm", "std"),
            )
            .sort_values("dice3d_mean", ascending=False)
        )
        for col in ("dice3d_mean", "dice3d_std", "hd95_mm_mean", "hd95_mm_std"):
            agg[col] = agg[col].round(4)
        agg["synthetic"] = False
        agg.to_csv(res_dir / "table1b_lits_real.csv", index=False)

    real_figs = sorted(
        list((ROOT / "runs").rglob("lits_seg_comparison.png"))
        + list((ROOT / "runs").rglob("msd_seg_comparison.png"))
    )
    if real_figs:
        (fig_dir / "lits_seg_comparison.png").write_bytes(real_figs[-1].read_bytes())

    pd.DataFrame(seg_rows).to_csv(res_dir / "table1_segmentation_synthetic.csv", index=False)
    pd.DataFrame(mesh_mold_rows).to_csv(res_dir / "table4_mesh_mold.csv", index=False)

    # 2. Hyperelastic Fitting (SYNTHETIC)
    df_ss = generate_synthetic_stress_strain(c10_kpa=22.0, c01_kpa=5.0, lam_max=2.8, noise_kpa=0.6, seed=seed)
    fit_table, fit_res = compare_hyperelastic_models(
        df_ss["stretch_lambda"].to_numpy(), df_ss["stress_kpa"].to_numpy(), seed=seed
    )
    fit_table["synthetic"] = True
    fit_table.to_csv(res_dir / "table2_hyperelastic_fit.csv", index=False)
    plot_hyperelastic_fits(
        df_ss["stretch_lambda"].to_numpy(),
        df_ss["stress_kpa"].to_numpy(),
        fit_res,
        fig_dir / "hyperelastic_fits.png",
        synthetic=True,
    )

    # 3. GP Recipe BayesOpt + GP Calibration Scatter (SYNTHETIC)
    bo_summary = benchmark_bo_vs_random(
        target_kpa=8.0, n_init=8, n_iter=10, n_reps=10, out_plot=fig_dir / "recipe_bo_convergence.png"
    )
    bo_summary.to_csv(res_dir / "table_recipe_bo.csv", index=False)

    rng = np.random.default_rng(seed)
    x_tr = np.column_stack([rng.uniform(0.0, 60.0, 14), rng.uniform(25.0, 80.0, 14)])
    df_gp_tr = pd.DataFrame(
        {
            "softener_pct": x_tr[:, 0],
            "cure_temp_c": x_tr[:, 1],
            "modulus_kpa": [synthetic_hidden_lab_modulus(float(a), float(b), rng) for a, b in x_tr],
            "synthetic": True,
        }
    )
    gp = fit_recipe_gp(df_gp_tr, seed=seed)
    x_te = np.column_stack([rng.uniform(0.0, 60.0, 25), rng.uniform(25.0, 80.0, 25)])
    y_te = np.array([synthetic_hidden_lab_modulus(float(a), float(b), None, 0.0) for a, b in x_te])
    lo, hi = np.array([0.0, 25.0]), np.array([60.0, 80.0])
    mu_te, sd_te = gp.predict((x_te - lo) / (hi - lo), return_std=True)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.errorbar(y_te, mu_te, yerr=sd_te, fmt="o", markersize=4, color="#1f7a8c", ecolor="#8fa3ab", capsize=2)
    lim = [0.0, max(float(y_te.max()), float(mu_te.max())) * 1.08]
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_xlabel("True modulus (kPa, SYNTHETIC)")
    ax.set_ylabel("GP predicted modulus ± 1σ (kPa)")
    ax.set_title("GP Recipe Calibration (Held-out, SYNTHETIC)")
    fig.tight_layout()
    fig.savefig(fig_dir / "gp_pred_vs_true.png", dpi=160)
    plt.close(fig)

    # 4. Needle-force ML (SYNTHETIC)
    n_tr = generate_needle_dataset(300, seed=seed, trace_id_offset=0)
    n_te = generate_needle_dataset(100, seed=seed + 1, trace_id_offset=1000)
    plot_needle_trace(n_te, fig_dir / "needle_force_trace.png")
    n_rep = train_and_evaluate(n_tr, n_te, seed=seed)
    n_rep.classifier_metrics["synthetic"] = True
    n_rep.regressor_metrics["synthetic"] = True
    n_rep.classifier_metrics.to_csv(res_dir / "table3_needle_classifier.csv", index=False)
    n_rep.regressor_metrics.to_csv(res_dir / "table3b_needle_regressor.csv", index=False)

    # 5. Ultrasound SoS Shift (SYNTHETIC)
    us_tis = simulate_bmode_phantom(speed_of_sound_m_s=1540.0, seed=seed)
    us_sil = simulate_bmode_phantom(speed_of_sound_m_s=1000.0, seed=seed, out_plot=fig_dir / "ultrasound_silicone.png")
    pd.DataFrame(
        [
            {
                "medium": "tissue_standard",
                "speed_of_sound_m_s": 1540.0,
                "true_depth_cm": us_tis.true_lesion_depth_cm,
                "displayed_depth_cm": round(us_tis.displayed_lesion_depth_cm, 3),
                "lesion_cnr": round(us_tis.lesion_cnr, 3),
                "synthetic": True,
            },
            {
                "medium": "pure_silicone",
                "speed_of_sound_m_s": 1000.0,
                "true_depth_cm": us_sil.true_lesion_depth_cm,
                "displayed_depth_cm": round(us_sil.displayed_lesion_depth_cm, 3),
                "lesion_cnr": round(us_sil.lesion_cnr, 3),
                "synthetic": True,
            },
        ]
    ).to_csv(res_dir / "table5_ultrasound_sos.csv", index=False)

    print("Generated all tables and figures in", paper_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
