"""PhantomForge Interactive Web Workbench (Streamlit).

Deployable on Streamlit Community Cloud / Hugging Face Spaces or locally via `make ui`.
Strictly separates REAL Kaggle LiTS clinical CT results from clearly labelled SYNTHETIC benchmarks.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phantomforge.imaging.ultrasound import simulate_bmode_phantom
from phantomforge.io import generate_synthetic_ct, window_hu
from phantomforge.materials.fit import (
    compare_hyperelastic_models,
    generate_synthetic_stress_strain,
    plot_hyperelastic_fits,
)
from phantomforge.materials.recipe_gp import (
    suggest_next_recipe,
    synthetic_hidden_lab_modulus,
)
from phantomforge.mesh import mask_to_mesh
from phantomforge.mold import generate_two_part_mold
from phantomforge.needle.classify import train_and_evaluate
from phantomforge.needle.simulate import generate_needle_dataset, simulate_trace
from phantomforge.segment.classical import segment_classical
from phantomforge.segment.metrics import dice_3d, hd95_mm

st.set_page_config(page_title="PhantomForge Workbench", layout="wide")

st.title("PhantomForge: CT-to-Castable Medical Phantom Workbench")
st.caption(
    "Research and learning only — not a medical device. "
    "Built for CAIR IIT Mandi Healthcare Robotics alignment | "
    "[Kaggle LiTS Run](https://www.kaggle.com/code/shuryans/notebook7519f9dcc6)"
)

tab_ct, tab_mold, tab_fit, tab_recipe, tab_needle = st.tabs(
    [
        "1. Real LiTS CT & Synthetic STL",
        "2. Two-Part Mold CAD",
        "3. Hyperelastic Material Fitter",
        "4. Silicone Recipe BayesOpt",
        "5. Needle ML & Ultrasound SoS",
    ]
)

with tab_ct:
    st.subheader("Real Clinical CT Results (Kaggle LiTS, 30 Patients, Tesla T4)")
    real_tbl = ROOT / "paper" / "results" / "table1b_lits_real.csv"
    real_cases = ROOT / "paper" / "results" / "table1b_lits_real_cases.csv"
    real_img = ROOT / "paper" / "figures" / "lits_seg_comparison.png"

    col_a, col_b = st.columns([1.1, 1.0])
    with col_a:
        if real_tbl.exists():
            st.dataframe(pd.read_csv(real_tbl), use_container_width=True, hide_index=True)
        if real_cases.exists():
            df_c = pd.read_csv(real_cases)
            piv = df_c.pivot(index="case", columns="method", values="dice3d")
            st.bar_chart(piv)
    with col_b:
        if real_img.exists():
            st.image(str(real_img), caption="Held-out LiTS Case 27 (REAL CLINICAL CT)")
        st.markdown(
            "- **Dataset**: `andrewmvd/liver-tumor-segmentation` (CC BY-NC-ND 4.0; Bilic et al. 2023)\n"
            "- **Notebook**: `https://www.kaggle.com/code/shuryans/notebook7519f9dcc6`\n"
            "- **Key takeaway**: Fine-tuned ResNet-34 U-Net reaches `0.91–0.97` Dice on 5/6 patients, "
            "while both U-Net and TotalSegmentator drop to `~0.25` on outlier Case 50."
        )

    st.divider()
    st.subheader("Interactive Synthetic CT → Classical Mask → Watertight STL (SYNTHETIC)")
    c1, c2, c3, c4 = st.columns(4)
    hu_lo = c1.slider("HU low", -50.0, 100.0, 45.0, 5.0)
    hu_hi = c2.slider("HU high", 60.0, 220.0, 95.0, 5.0)
    noise_hu = c3.slider("Scanner noise σ (HU)", 0.0, 40.0, 8.0, 2.0)
    stl_scale = c4.slider("STL scale factor", 0.4, 1.0, 0.7, 0.05)

    ct_vol, gt_vol = generate_synthetic_ct(
        shape=(72, 72, 48), spacing_mm=(1.5, 1.5, 1.5), noise_std_hu=noise_hu, seed=42
    )
    pred_mask = segment_classical(
        ct_vol.data, hu_low=hu_lo, hu_high=hu_hi, smooth_sigma=1.0, closing_radius=2
    )
    dice = dice_3d(pred_mask, gt_vol.data)
    hd95 = hd95_mm(pred_mask, gt_vol.data, ct_vol.spacing_mm)

    m1, m2, m3 = st.columns(3)
    m1.metric("3D Dice (SYNTHETIC)", f"{dice:.4f}")
    m2.metric("HD95 (mm, SYNTHETIC)", f"{hd95:.2f}" if np.isfinite(hd95) else "NaN")

    z = ct_vol.data.shape[2] // 2
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.1))
    for a, ttl, ov in zip(
        ax,
        ["Synthetic CT", "Ground Truth", "Classical Mask"],
        [None, gt_vol.data, pred_mask],
        strict=True,
    ):
        a.imshow(np.rot90(window_hu(ct_vol.data[:, :, z])), cmap="gray")
        if ov is not None:
            a.imshow(np.rot90(ov[:, :, z]), alpha=0.45, cmap="cool")
        a.set_title(ttl)
        a.axis("off")
    fig.suptitle("Interactive Synthetic CT Segmentation (SYNTHETIC)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    if pred_mask.any():
        with tempfile.TemporaryDirectory() as tmp:
            stl_p = Path(tmp) / "liver_synthetic.stl"
            mrep = mask_to_mesh(pred_mask, ct_vol.spacing_mm, out_path=stl_p, scale=stl_scale)
            m3.metric(
                "Mesh Volume (mL)",
                f"{mrep.mesh_volume_ml:.2f} (err {mrep.volume_error_pct:.2f}%)",
            )
            st.session_state["demo_stl_bytes"] = stl_p.read_bytes()
            st.download_button(
                "Download Watertight STL (SYNTHETIC)",
                data=st.session_state["demo_stl_bytes"],
                file_name=f"liver_synthetic_scale{int(stl_scale*100)}.stl",
                mime="application/octet-stream",
            )

with tab_mold:
    st.subheader("Parametric Two-Part Casting Mold (OpenCASCADE `cadquery-ocp`)")
    st.write("Upload any watertight organ `.stl` (or use the synthetic liver STL generated in Tab 1).")
    up_stl = st.file_uploader("Upload organ STL (optional)", type=["stl"])
    mc1, mc2, mc3 = st.columns(3)
    wall_mm = mc1.slider("Wall margin (mm)", 6.0, 25.0, 12.0, 1.0)
    sprue_r = mc2.slider("Pour sprue radius (mm)", 2.5, 10.0, 5.0, 0.5)
    vent_r = mc3.slider("Air vent radius (mm)", 1.0, 4.0, 2.0, 0.5)

    if st.button("Generate Two-Part Mold", type="primary"):
        stl_bytes = up_stl.read() if up_stl is not None else st.session_state.get("demo_stl_bytes")
        if not stl_bytes:
            st.warning("Visit Tab 1 first to generate the demo STL, or upload a watertight .stl file.")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                in_stl = Path(tmp) / "organ.stl"
                in_stl.write_bytes(stl_bytes)
                mold_out = Path(tmp) / "molds"
                rep = generate_two_part_mold(
                    in_stl,
                    mold_out,
                    wall_margin_mm=wall_mm,
                    sprue_radius_mm=sprue_r,
                    vent_radius_mm=vent_r,
                )
                r1, r2, r3 = st.columns(3)
                r1.metric("Organ Volume (mL)", f"{rep.organ_volume_ml:.2f}")
                r2.metric("Cavity Error (%)", f"{rep.cavity_error_pct:.3f}%")
                r3.metric("Halves Watertight", f"{rep.top_watertight} / {rep.bottom_watertight}")
                d1, d2 = st.columns(2)
                d1.download_button(
                    "Download mold_top.stl",
                    data=rep.mold_top_stl.read_bytes(),
                    file_name="mold_top.stl",
                    mime="application/octet-stream",
                )
                d2.download_button(
                    "Download mold_bottom.stl",
                    data=rep.mold_bottom_stl.read_bytes(),
                    file_name="mold_bottom.stl",
                    mime="application/octet-stream",
                )

with tab_fit:
    st.subheader("Hyperelastic Stress-Strain Model Fitter")
    up_ss = st.file_uploader(
        "Upload tensile/compression CSV (`stretch_lambda,stress_kpa`)", type=["csv"], key="ss_csv"
    )
    if up_ss is not None:
        df_ss = pd.read_csv(up_ss)
        is_syn = bool(df_ss["synthetic"].iloc[0]) if "synthetic" in df_ss.columns else False
    else:
        fc1, fc2, fc3 = st.columns(3)
        c10_in = fc1.slider("Synthetic C10 (kPa)", 3.0, 50.0, 22.0, 1.0)
        c01_in = fc2.slider("Synthetic C01 (kPa)", 0.5, 15.0, 5.0, 0.5)
        lam_in = fc3.slider("Max stretch λ", 1.2, 3.0, 2.8, 0.1)
        df_ss = generate_synthetic_stress_strain(
            c10_kpa=c10_in, c01_kpa=c01_in, lam_max=lam_in, noise_kpa=0.6, seed=42
        )
        is_syn = True

    table, res_map = compare_hyperelastic_models(
        df_ss["stretch_lambda"].to_numpy(), df_ss["stress_kpa"].to_numpy(), seed=42
    )
    st.dataframe(table, use_container_width=True, hide_index=True)
    with tempfile.TemporaryDirectory() as tmp:
        fig_p = Path(tmp) / "fit.png"
        plot_hyperelastic_fits(
            df_ss["stretch_lambda"].to_numpy(),
            df_ss["stress_kpa"].to_numpy(),
            res_map,
            fig_p,
            synthetic=is_syn,
        )
        st.image(str(fig_p))

with tab_recipe:
    st.subheader("Silicone Recipe Bayesian Optimization (`>= 8` Measured Rows Required)")
    up_rec = st.file_uploader(
        "Upload measured recipe CSV (`softener_pct,cure_temp_c,modulus_kpa`)", type=["csv"], key="rec_csv"
    )
    rc1, rc2 = st.columns(2)
    target_kpa = rc1.slider("Target modulus (kPa)", 3.0, 30.0, 8.0, 0.5)
    kappa = rc2.slider("Exploration weight κ", 0.0, 3.0, 1.0, 0.25)

    if up_rec is not None:
        df_rec = pd.read_csv(up_rec)
        rec_syn = bool(df_rec["synthetic"].iloc[0]) if "synthetic" in df_rec.columns else False
    else:
        rng = np.random.default_rng(42)
        soft = rng.uniform(0.0, 60.0, 10)
        temp = rng.uniform(25.0, 80.0, 10)
        df_rec = pd.DataFrame(
            {
                "softener_pct": soft,
                "cure_temp_c": temp,
                "modulus_kpa": [
                    synthetic_hidden_lab_modulus(float(s), float(t), rng)
                    for s, t in zip(soft, temp, strict=True)
                ],
                "synthetic": True,
            }
        )
        rec_syn = True

    st.write(f"Input rows: `{len(df_rec)}` ({'SYNTHETIC demo' if rec_syn else 'Uploaded CSV'})")
    st.dataframe(df_rec.head(12), use_container_width=True, hide_index=True)
    try:
        sug = suggest_next_recipe(df_rec, target_kpa=target_kpa, kappa=kappa, seed=42)
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Suggested Softener %", f"{sug.softener_pct:.2f}%")
        sc2.metric("Suggested Cure Temp (°C)", f"{sug.cure_temp_c:.1f} °C")
        sc3.metric("Predicted Modulus (kPa)", f"{sug.predicted_kpa:.2f} ± {sug.uncertainty_kpa:.2f}")
    except ValueError as exc:
        st.error(str(exc))

with tab_needle:
    col_n, col_u = st.columns(2)
    with col_n:
        st.subheader("Needle-Force Trace & ML (SYNTHETIC)")
        e_kpa = st.slider("Liver stiffness E (kPa)", 3.0, 30.0, 8.0, 1.0)
        diam = st.slider("Needle diameter (mm)", 0.5, 1.6, 0.9, 0.1)
        depths, forces, _ = simulate_trace(e_kpa, diam, np.random.default_rng(7))
        fig_n, ax_n = plt.subplots(figsize=(5.5, 3.2))
        ax_n.plot(depths, forces, color="#1f7a8c", lw=1.8)
        ax_n.set_xlabel("Depth (mm)")
        ax_n.set_ylabel("Force (N)")
        ax_n.set_title("Simulated Needle Force (SYNTHETIC)")
        fig_n.tight_layout()
        st.pyplot(fig_n)
        plt.close(fig_n)

        if st.button("Run Trace-Wise ML Benchmark (120/40 traces)"):
            tr_df = generate_needle_dataset(120, seed=42, trace_id_offset=0)
            te_df = generate_needle_dataset(40, seed=99, trace_id_offset=1000)
            rep = train_and_evaluate(tr_df, te_df, seed=42)
            st.write("Layer classifier (held-out traces, no `depth_mm`):")
            st.dataframe(rep.classifier_metrics, use_container_width=True, hide_index=True)
            st.info(rep.sim_to_real_note)

    with col_u:
        st.subheader("Ultrasound B-Mode Speed-of-Sound Shift (SYNTHETIC)")
        sos = st.slider("Phantom speed of sound (m/s)", 900.0, 1650.0, 1000.0, 20.0)
        freq = st.slider("Probe frequency (MHz)", 2.0, 12.0, 5.0, 0.5)
        tgc = st.checkbox("Time-gain compensation (TGC)", value=False)
        with tempfile.TemporaryDirectory() as tmp:
            us_png = Path(tmp) / "us.png"
            us_res = simulate_bmode_phantom(
                freq_mhz=freq, speed_of_sound_m_s=sos, tgc=tgc, seed=42, out_plot=us_png
            )
            st.metric(
                "Displayed Lesion Depth (true 4.50 cm)",
                f"{us_res.displayed_lesion_depth_cm:.2f} cm",
                delta=f"{us_res.displayed_lesion_depth_cm - 4.50:+.2f} cm",
            )
            st.image(str(us_png))
