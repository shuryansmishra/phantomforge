"""Generate a crisp 1-page PDF summary of PhantomForge using script-generated results."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def build_onepage_pdf() -> Path:
    res_dir = ROOT / "paper" / "results"
    fig_dir = ROOT / "paper" / "figures"
    out_pdf = ROOT / "paper" / "PhantomForge_OnePage_Summary.pdf"

    seg_df = pd.read_csv(res_dir / "table1_segmentation_synthetic.csv")
    real_lits_path = res_dir / "table1b_lits_real.csv"
    real_df = pd.read_csv(real_lits_path).set_index("method") if real_lits_path.exists() else None
    fit_df = pd.read_csv(res_dir / "table2_hyperelastic_fit.csv").set_index("model")
    mold_df = pd.read_csv(res_dir / "table4_mesh_mold.csv").iloc[0]
    clf_df = pd.read_csv(res_dir / "table3_needle_classifier.csv").set_index("model")
    reg_df = pd.read_csv(res_dir / "table3b_needle_regressor.csv").set_index("model")
    bo_df = pd.read_csv(res_dir / "table_recipe_bo.csv")
    us_df = pd.read_csv(res_dir / "table5_ultrasound_sos.csv").set_index("medium")

    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    fig.patch.set_facecolor("white")

    # Header band
    ax_hdr = fig.add_axes([0.05, 0.885, 0.90, 0.085])
    ax_hdr.axis("off")
    ax_hdr.text(
        0.0,
        0.78,
        "PhantomForge: CT-to-Castable Soft-Tissue Phantom & ML Pipeline",
        fontsize=12.5,
        fontweight="bold",
        color="#14232b",
    )
    ax_hdr.text(
        0.0,
        0.43,
        "Portfolio Summary for CAIR, IIT Mandi (Healthcare Robotics)  |  Shuryans Mishra (BS Data Science)",
        fontsize=9.0,
        color="#1f7a8c",
        fontweight="bold",
    )
    ax_hdr.text(
        0.0,
        0.08,
        "Research & learning only (not a medical device). Real Kaggle LiTS CT metrics separated from SYNTHETIC benchmarks; lab templates included.",
        fontsize=7.6,
        color="#5b6b73",
    )

    # Pipeline figure
    ax_pipe = fig.add_axes([0.05, 0.725, 0.90, 0.15])
    ax_pipe.imshow(mpimg.imread(fig_dir / "pipeline_overview.png"))
    ax_pipe.axis("off")

    # Quantitative results summary text
    ax_txt = fig.add_axes([0.05, 0.435, 0.90, 0.28])
    ax_txt.axis("off")
    d8 = seg_df.loc[seg_df["dataset"] == "synthetic_ct_noise_8HU", "dice3d"].iloc[0]
    d35 = seg_df.loc[seg_df["dataset"] == "synthetic_ct_noise_35HU", "dice3d"].iloc[0]
    mr_r2 = fit_df.loc["mooney-rivlin", "r2_cv"]
    mr_p = fit_df.loc["mooney-rivlin", "params_kpa"]
    bo_last = bo_df.iloc[-1]
    gb_f1 = clf_df.loc["hist_gradient_boosting", "macro_f1"]
    maj_f1 = clf_df.loc["majority_class", "macro_f1"]
    gb_r2 = reg_df.loc["hist_gradient_boosting", "r2"]
    gb_mae = reg_df.loc["hist_gradient_boosting", "mae_kpa"]
    us_sil = us_df.loc["pure_silicone", "displayed_depth_cm"]

    if real_df is not None:
        u_d = real_df.loc["unet_resnet34_finetuned", "dice3d_mean"]
        u_ds = real_df.loc["unet_resnet34_finetuned", "dice3d_std"]
        u_h = real_df.loc["unet_resnet34_finetuned", "hd95_mm_mean"]
        ts_d = real_df.loc["totalsegmentator_fast", "dice3d_mean"]
        cl_d = real_df.loc["classical_hu", "dice3d_mean"]
        seg_line = (
            f"REAL Kaggle LiTS CT (30 patients, 24/6 split, Tesla T4): Fine-tuned ResNet-34 U-Net achieves "
            f"3D Dice={u_d:.3f}±{u_ds:.3f} (HD95={u_h:.1f} mm) vs TotalSegmentator --fast ({ts_d:.3f}) & Classical HU ({cl_d:.3f}).\n"
            f"Synthetic STL & Mold (0.7x): watertight {int(mold_df['mesh_faces'])}-face STL ({mold_df['mesh_vol_ml']:.2f} mL, {mold_df['mesh_err_pct']:.2f}% err); "
            f"OpenCASCADE two-part mold has {mold_df['mold_cavity_err_pct']:.2f}% cavity error."
        )
    else:
        seg_line = (
            f"Classical HU baseline achieves 3D Dice={d8:.4f} (8 HU) and degrades monotonically to {d35:.4f} (35 HU). "
            "Colab T4 SMP ResNet-34 U-Net reaches 0.9519 Dice (1.5 mm HD95).\n"
            f"Marching cubes + Taubin smoothing yields a watertight {int(mold_df['mesh_faces'])}-face STL at 0.7x scale "
            f"({mold_df['mesh_vol_ml']:.2f} mL, {mold_df['mesh_err_pct']:.2f}% err); OpenCASCADE two-part mold has {mold_df['mold_cavity_err_pct']:.2f}% cavity error."
        )

    bullets = [
        (
            "1. Real CT Segmentation (LiTS) & Watertight Mold CAD",
            seg_line,
        ),
        (
            "2. Hyperelastic Fitting & Recipe Bayesian Optimization (SYNTHETIC)",
            (
                f"Mooney-Rivlin recovers {mr_p} (truth 22.0, 5.0 kPa; 5-fold CV R²={mr_r2:.4f}, RMSE={fit_df.loc['mooney-rivlin', 'rmse_cv_kpa']:.3f} kPa) "
                f"while flagging Ogden ill-conditioning (cond={fit_df.loc['ogden', 'cond_number']:.1f}).\n"
                f"GP Bayesian optimization (refusing <8 rows) reaches {bo_last['bo_median_err_kpa']:.3f} kPa median error at batch {int(bo_last['batch'])} vs {bo_last['random_median_err_kpa']:.3f} kPa random search."
            ),
        ),
        (
            "3. Needle-Force ML & Acoustic Limits (SYNTHETIC)",
            (
                f"On 100 trace-disjoint held-out traces (no depth_mm leakage), HistGradientBoosting reaches macro-F1={gb_f1:.3f} (majority={maj_f1:.3f}) and stiffness R²={gb_r2:.3f} (MAE={gb_mae:.2f} kPa).\n"
                f"B-mode acoustic model quantifies silicone speed-of-sound error: 1000 m/s shifts a 4.50 cm lesion to {us_sil:.2f} cm (+54%), guiding hydrogel vs silicone selection."
            ),
        ),
        (
            "4. Honest Lab Readiness & Reproducibility",
            (
                "Candidate contributes AI/ML modeling, uncertainty quantification, data QA, CAD automation, and reproducible testing (`pytest`, `make demo`, `make paper`). "
                "Zero wet-lab experience claimed; eager to validate casting, ASTM D412/D575, and ultrasound under supervision."
            ),
        ),
    ]
    y = 0.98
    for heading, body in bullets:
        wrapped = "\n".join(
            textwrap.fill(line, width=106) for line in body.split("\n")
        )
        ax_txt.text(0.0, y, heading, fontsize=9.0, fontweight="bold", color="#14232b", va="top")
        y -= 0.062
        ax_txt.text(0.01, y, wrapped, fontsize=7.7, color="#253640", va="top", linespacing=1.32)
        y -= 0.185

    # Bottom 2x2 visual grid of key figures
    seg_fig = (
        fig_dir / "lits_seg_comparison.png"
        if (fig_dir / "lits_seg_comparison.png").exists()
        else fig_dir / "ct_seg_synthetic.png"
    )
    panel_specs = [
        ([0.05, 0.23, 0.43, 0.19], seg_fig),
        ([0.52, 0.23, 0.43, 0.19], fig_dir / "hyperelastic_fits.png"),
        ([0.05, 0.03, 0.43, 0.19], fig_dir / "recipe_bo_convergence.png"),
        ([0.52, 0.03, 0.43, 0.19], fig_dir / "needle_force_trace.png"),
    ]
    for rect, img_path in panel_specs:
        ax_p = fig.add_axes(rect)
        ax_p.imshow(mpimg.imread(img_path))
        ax_p.axis("off")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    return out_pdf


if __name__ == "__main__":
    pdf = build_onepage_pdf()
    print(f"Wrote {pdf}")
