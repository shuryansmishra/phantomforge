"""Typer CLI entry point for PhantomForge."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from phantomforge import __version__
from phantomforge.config import load_config
from phantomforge.imaging.ultrasound import simulate_bmode_phantom
from phantomforge.io import CTVolume, generate_synthetic_ct, load_nifti, save_nifti
from phantomforge.materials.fit import (
    compare_hyperelastic_models,
    fit_hyperelastic_model,
    generate_synthetic_stress_strain,
    plot_hyperelastic_fits,
)
from phantomforge.materials.recipe_gp import (
    benchmark_bo_vs_random,
    suggest_next_recipe,
    synthetic_hidden_lab_modulus,
)
from phantomforge.mesh import mask_to_mesh
from phantomforge.mold import generate_two_part_mold
from phantomforge.needle.classify import train_and_evaluate
from phantomforge.needle.simulate import generate_needle_dataset, plot_needle_trace
from phantomforge.segment.classical import segment_classical
from phantomforge.segment.metrics import dice_3d, hd95_mm
from phantomforge.segment.totalseg import segment_totalseg
from phantomforge.segment.unet import predict_volume_unet

app = typer.Typer(
    name="phantomforge",
    help="CT-to-castable soft-tissue phantom pipeline (research/learning only, not a medical device).",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print PhantomForge version."""
    typer.echo(f"phantomforge {__version__}")


@app.command()
def segment(
    input_path: Annotated[Path, typer.Option("--input", help="Input CT NIfTI (.nii/.nii.gz)")],
    method: Annotated[
        str, typer.Option("--method", help="classical | totalseg | unet")
    ] = "classical",
    out_path: Annotated[Path, typer.Option("--out", help="Output binary mask NIfTI")] = Path(
        "outputs/mask.nii.gz"
    ),
    checkpoint: Annotated[
        Path | None, typer.Option("--checkpoint", help="PyTorch weights for --method unet")
    ] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config path")] = None,
) -> None:
    """Segment an organ from a CT NIfTI volume."""
    cfg = load_config(config)
    ct = load_nifti(input_path)
    m_key = method.lower()
    if m_key == "classical":
        c_cfg = cfg["segmentation"]["classical"]
        mask_arr = segment_classical(
            ct.data,
            hu_low=float(c_cfg["hu_low"]),
            hu_high=float(c_cfg["hu_high"]),
            smooth_sigma=float(c_cfg["smooth_sigma"]),
            closing_radius=int(c_cfg["closing_radius"]),
            keep_largest=bool(c_cfg["keep_largest"]),
        )
        mask_vol = CTVolume(
            data=mask_arr, spacing_mm=ct.spacing_mm, affine=ct.affine, synthetic=ct.synthetic
        )
    elif m_key == "totalseg":
        mask_vol = segment_totalseg(input_path, out_path.parent / "totalseg_tmp")
    elif m_key == "unet":
        if checkpoint is None:
            raise typer.BadParameter("--checkpoint is required when --method unet")
        mask_arr = predict_volume_unet(ct.data, checkpoint)
        mask_vol = CTVolume(
            data=mask_arr, spacing_mm=ct.spacing_mm, affine=ct.affine, synthetic=ct.synthetic
        )
    else:
        raise typer.BadParameter(f"Unknown method '{method}'. Choose classical|totalseg|unet.")

    save_nifti(mask_vol, out_path, dtype=np.uint8)
    typer.echo(f"Saved mask ({m_key}) to {out_path} | spacing={ct.spacing_mm}")


@app.command()
def mesh(
    mask_path: Annotated[Path, typer.Option("--mask", help="Input binary organ mask NIfTI")],
    scale: Annotated[float, typer.Option("--scale", help="Isotropic scale factor (e.g. 0.7)")] = 0.7,
    out_path: Annotated[Path, typer.Option("--out", help="Output STL path")] = Path(
        "outputs/liver.stl"
    ),
    taubin_iters: Annotated[
        int, typer.Option("--taubin-iters", help="Taubin smoothing iterations")
    ] = 15,
) -> None:
    """Convert a 3D binary organ mask to a smoothed, watertight STL mesh."""
    mask_vol = load_nifti(mask_path)
    rep = mask_to_mesh(
        mask_vol.data > 0.5,
        mask_vol.spacing_mm,
        out_path=out_path,
        scale=scale,
        taubin_iterations=taubin_iters,
    )
    typer.echo(
        f"STL: {out_path} | faces={rep.faces} | watertight={rep.is_watertight} | "
        f"mesh_vol={rep.mesh_volume_ml:.2f} mL (err={rep.volume_error_pct:.2f}%)"
    )


@app.command()
def mold(
    mesh_path: Annotated[Path, typer.Option("--mesh", help="Input watertight organ STL")],
    wall: Annotated[float, typer.Option("--wall", help="Mold wall margin in mm")] = 15.0,
    out_dir: Annotated[Path, typer.Option("--out", help="Output directory for mold STLs")] = Path(
        "outputs/molds"
    ),
) -> None:
    """Generate a parametric two-part casting mold (mold_top.stl, mold_bottom.stl)."""
    rep = generate_two_part_mold(mesh_path, out_dir, wall_margin_mm=wall)
    typer.echo(
        f"Molds saved to {out_dir} | organ={rep.organ_volume_ml:.2f} mL | "
        f"cavity={rep.cavity_volume_ml:.2f} mL (err={rep.cavity_error_pct:.2f}%) | "
        f"watertight=(top={rep.top_watertight}, bottom={rep.bottom_watertight}) | "
        f"pins={rep.n_pins}, vents={rep.n_vents}"
    )


@app.command()
def fit(
    data_path: Annotated[Path, typer.Option("--data", help="Stress-strain CSV (stretch_lambda,stress_kpa)")],
    model: Annotated[
        str, typer.Option("--model", help="neo-hookean | mooney-rivlin | ogden")
    ] = "mooney-rivlin",
    out_plot: Annotated[
        Path | None, typer.Option("--out-plot", help="Optional output comparison plot PNG")
    ] = None,
) -> None:
    """Fit hyperelastic constitutive models with parameter SEs and K-fold CV."""
    df = pd.read_csv(data_path)
    lam = df["stretch_lambda"].to_numpy(dtype=np.float64)
    stress = df["stress_kpa"].to_numpy(dtype=np.float64)
    is_syn = bool(df["synthetic"].iloc[0]) if "synthetic" in df.columns else False

    res = fit_hyperelastic_model(lam, stress, model_name=model)
    typer.echo(
        f"{res.model_name}: params={res.params} | se={res.param_se} | "
        f"R2_cv={res.r2_cv:.4f} | RMSE_cv={res.rmse_cv_kpa:.3f} kPa"
    )
    if res.identifiability_warning:
        typer.echo(f"WARNING: {res.identifiability_warning}")

    if out_plot is not None:
        _, all_res = compare_hyperelastic_models(lam, stress)
        plot_hyperelastic_fits(lam, stress, all_res, out_plot, synthetic=is_syn)
        typer.echo(f"Saved fit plot to {out_plot}")


@app.command()
def recipe(
    target_kpa: Annotated[float, typer.Option("--target-kpa", help="Target modulus (kPa)")] = 8.0,
    data_path: Annotated[
        Path, typer.Option("--data", help="Measured batch CSV (materials_template.csv schema)")
    ] = Path("docs/materials_template.csv"),
    kappa: Annotated[float, typer.Option("--kappa", help="UCB exploration weight")] = 1.0,
) -> None:
    """Fit a Gaussian process on >=8 measured batches and suggest the next silicone recipe."""
    df = pd.read_csv(data_path)
    sug = suggest_next_recipe(df, target_kpa=target_kpa, kappa=kappa)
    typer.echo(
        f"Suggested recipe: softener={sug.softener_pct:.2f}% | cure_temp={sug.cure_temp_c:.1f} C | "
        f"predicted={sug.predicted_kpa:.2f} ± {sug.uncertainty_kpa:.2f} kPa (target={target_kpa:.2f})"
    )


@app.command()
def needle(
    simulate: Annotated[
        int, typer.Option("--simulate", help="Number of synthetic traces to simulate (split 75/25)")
    ] = 400,
    train: Annotated[bool, typer.Option("--train", help="Train layer classifier and stiffness regressor")] = True,
    out_dir: Annotated[Path, typer.Option("--out", help="Output directory for needle plots/metrics")] = Path(
        "outputs/needle"
    ),
) -> None:
    """Simulate domain-randomized needle-insertion traces (SYNTHETIC) and evaluate ML models."""
    n_train = max(20, round(simulate * 0.75))
    n_test = max(10, simulate - n_train)
    train_df = generate_needle_dataset(n_train, seed=42, trace_id_offset=0)
    test_df = generate_needle_dataset(n_test, seed=99, trace_id_offset=10000)

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_needle_trace(test_df, out_dir / "needle_trace_synthetic.png")

    if train:
        rep = train_and_evaluate(train_df, test_df, seed=42)
        rep.classifier_metrics.to_csv(out_dir / "needle_classifier_metrics.csv", index=False)
        rep.regressor_metrics.to_csv(out_dir / "needle_regressor_metrics.csv", index=False)
        typer.echo("Layer classifier (SYNTHETIC held-out traces):")
        typer.echo(rep.classifier_metrics.to_string(index=False))
        typer.echo("Stiffness regressor (SYNTHETIC held-out traces):")
        typer.echo(rep.regressor_metrics.to_string(index=False))
        typer.echo(f"NOTE: {rep.sim_to_real_note}")


@app.command()
def demo(
    out_dir: Annotated[
        Path, typer.Option("--out", help="Output directory for synthetic end-to-end demo")
    ] = Path("outputs/demo"),
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config path")] = None,
) -> None:
    """Run the full PhantomForge pipeline end-to-end on clearly labelled SYNTHETIC data."""
    cfg = load_config(config)
    seed = int(cfg["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic CT + Classical Segmentation
    ct_cfg = cfg["ct"]
    ct_vol, gt_vol = generate_synthetic_ct(
        shape=tuple(int(x) for x in ct_cfg["synthetic_shape"]),
        spacing_mm=tuple(float(x) for x in ct_cfg["synthetic_spacing_mm"]),
        noise_std_hu=8.0,
        seed=seed,
    )
    save_nifti(ct_vol, out_dir / "synthetic_ct.nii.gz")
    seg_cfg = cfg["segmentation"]["classical"]
    pred_mask = segment_classical(
        ct_vol.data,
        hu_low=float(seg_cfg["hu_low"]),
        hu_high=float(seg_cfg["hu_high"]),
        smooth_sigma=float(seg_cfg["smooth_sigma"]),
        closing_radius=int(seg_cfg["closing_radius"]),
        keep_largest=bool(seg_cfg["keep_largest"]),
    )
    save_nifti(
        CTVolume(data=pred_mask, spacing_mm=ct_vol.spacing_mm, affine=ct_vol.affine, synthetic=True),
        out_dir / "synthetic_mask.nii.gz",
        dtype=np.uint8,
    )
    dice = dice_3d(pred_mask, gt_vol.data)
    hd95 = hd95_mm(pred_mask, gt_vol.data, ct_vol.spacing_mm)

    # 2. Watertight STL Mesh & Two-part Mold
    mesh_rep = mask_to_mesh(
        pred_mask,
        ct_vol.spacing_mm,
        out_path=out_dir / "liver_synthetic.stl",
        scale=float(cfg["mesh"]["scale"]),
        taubin_iterations=int(cfg["mesh"]["taubin_iterations"]),
    )
    mold_rep = generate_two_part_mold(
        out_dir / "liver_synthetic.stl",
        out_dir / "molds",
        wall_margin_mm=float(cfg["mold"]["wall_margin_mm"]),
    )

    # 3. Hyperelastic Fitting (SYNTHETIC)
    df_ss = generate_synthetic_stress_strain(seed=seed)
    df_ss.to_csv(out_dir / "synthetic_stress_strain.csv", index=False)
    fit_table, fit_res = compare_hyperelastic_models(
        df_ss["stretch_lambda"].to_numpy(), df_ss["stress_kpa"].to_numpy(), seed=seed
    )
    fit_table.to_csv(out_dir / "synthetic_hyperelastic_fit.csv", index=False)
    plot_hyperelastic_fits(
        df_ss["stretch_lambda"].to_numpy(),
        df_ss["stress_kpa"].to_numpy(),
        fit_res,
        out_dir / "hyperelastic_fits_synthetic.png",
        synthetic=True,
    )

    # 4. GP Recipe BayesOpt (SYNTHETIC)
    rng = np.random.default_rng(seed)
    soft = rng.uniform(0.0, 60.0, size=10)
    temp = rng.uniform(25.0, 80.0, size=10)
    df_rec = pd.DataFrame(
        {
            "softener_pct": soft,
            "cure_temp_c": temp,
            "modulus_kpa": [synthetic_hidden_lab_modulus(float(s), float(t), rng) for s, t in zip(soft, temp, strict=True)],
            "synthetic": True,
        }
    )
    sug = suggest_next_recipe(df_rec, target_kpa=float(cfg["recipe_bo"]["target_kpa"]), seed=seed)
    benchmark_bo_vs_random(
        target_kpa=float(cfg["recipe_bo"]["target_kpa"]),
        n_init=8,
        n_iter=6,
        n_reps=5,
        out_plot=out_dir / "recipe_bo_synthetic.png",
    )

    # 5. Needle-force ML (SYNTHETIC)
    n_df_tr = generate_needle_dataset(120, seed=seed, trace_id_offset=0)
    n_df_te = generate_needle_dataset(40, seed=seed + 1, trace_id_offset=1000)
    plot_needle_trace(n_df_te, out_dir / "needle_trace_synthetic.png")
    needle_rep = train_and_evaluate(n_df_tr, n_df_te, seed=seed)

    # 6. Ultrasound Acoustic Shift (SYNTHETIC)
    us_sil = simulate_bmode_phantom(
        speed_of_sound_m_s=1000.0, seed=seed, out_plot=out_dir / "ultrasound_silicone_synthetic.png"
    )

    typer.echo(f"=== PhantomForge Demo Complete (ALL DATA SYNTHETIC, out={out_dir}) ===")
    typer.echo(f"1. Segmentation (classical): Dice={dice:.3f}, HD95={hd95:.2f} mm")
    typer.echo(
        f"2. Mesh STL: watertight={mesh_rep.is_watertight}, vol={mesh_rep.mesh_volume_ml:.2f} mL "
        f"(err={mesh_rep.volume_error_pct:.2f}%)"
    )
    typer.echo(
        f"3. Two-part mold: cavity_err={mold_rep.cavity_error_pct:.2f}%, "
        f"watertight=({mold_rep.top_watertight}, {mold_rep.bottom_watertight})"
    )
    typer.echo(f"4. Mooney-Rivlin CV R2={fit_res['mooney-rivlin'].r2_cv:.4f}")
    typer.echo(
        f"5. Next silicone recipe: softener={sug.softener_pct:.1f}%, temp={sug.cure_temp_c:.1f} C -> "
        f"{sug.predicted_kpa:.2f}±{sug.uncertainty_kpa:.2f} kPa"
    )
    gb_acc = needle_rep.classifier_metrics.set_index("model").loc["hist_gradient_boosting", "accuracy"]
    typer.echo(f"6. Needle layer classifier (HistGBT) acc={gb_acc:.3f}")
    typer.echo(
        f"7. Ultrasound (1000 m/s silicone): true depth 4.50 cm -> displayed {us_sil.displayed_lesion_depth_cm:.2f} cm"
    )


if __name__ == "__main__":
    app()
