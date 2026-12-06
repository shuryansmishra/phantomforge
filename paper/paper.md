# PhantomForge: An Open, ML-Assisted Pipeline from CT to Castable Soft-Tissue Phantom Designs

> **Research and learning only — not a medical device, not clinical advice.**

## Abstract
Anatomical soft-tissue phantoms provide known physical ground truth for validating imaging systems, surgical/diagnostic robotics, and clinical training workflows without patient risk, yet phantom fabrication typically chains separate segmentation, CAD, material characterization, and testing tools manually. We present **PhantomForge**, an open-source, reproducible Python pipeline that converts 3D CT volumes into watertight surface meshes and two-part silicone casting molds, fits nonlinear hyperelastic constitutive models with parameter uncertainty and identifiability diagnostics, guides elastomer formulation via Gaussian-process Bayesian optimization, and evaluates needle-insertion force traces with leakage-free machine learning. Every table and figure below is generated reproducibly by `make paper` ([experiments/run_all.py](../experiments/run_all.py)), supplemented by a **real-patient Kaggle LiTS CT experiment** on `Tesla T4` ([PhantomForge_Kaggle_LiTS.ipynb](../notebooks/PhantomForge_Kaggle_LiTS.ipynb)) and a Colab `Tesla T4` synthetic U-Net verification ([experiments/train_synthetic_colab.py](../experiments/train_synthetic_colab.py)). Real CT segmentation results are strictly separated from clearly labelled **SYNTHETIC** downstream benchmarks; wet-lab casting, tensile, and ultrasound validation templates are provided for supervised laboratory execution.

---

## 1. Introduction
Healthcare robotics research—such as autonomous and telerobotic diagnostic ultrasound and image-guided needle interventions pursued at CAIR, IIT Mandi—relies on repeatable phantoms whose geometry, elasticity, and acoustic behavior approximate human tissue. Building these phantoms by hand across disconnected GUIs introduces irreproducible scaling errors, unquantified constitutive fits, and ad-hoc trial-and-error silicone mixing. PhantomForge connects all stages in a single tested CLI and Python API while isolating heavy deep learning on Google Colab GPUs and enforcing strict separation between synthetic and measured data.

## 2. Related Work
Open biomedical segmentation frameworks including **nnU-Net** (Apache-2.0), **MONAI** (Apache-2.0), and **TotalSegmentator** (Apache-2.0 for the default `total` task) provide strong volumetric baselines on clinical CT benchmarks such as **LiTS** (Bilic et al., 2023, CC BY-NC-ND 4.0). Soft-tissue phantom materials span silicone elastomers (Ecoflex, PDMS), hydrogels (agar, gelatin, PVA cryogel), and SEBS copolymers, where in vivo elastography reports liver stiffness around 3–6 kPa (target phantom design 3–10 kPa; ex vivo indentation 10–26 kPa) and pure silicones exhibit acoustic speeds (~980–1120 m/s) well below the 1540 m/s clinical ultrasound assumption. PhantomForge integrates `nibabel`, `scikit-image`, `trimesh`, OpenCASCADE (`cadquery-ocp`), `scipy`, and `scikit-learn` into one version-pinned workflow.

## 3. Method
1. **CT I/O & Segmentation (`io.py`, `segment/`)**: Volumes are canonicalized to RAS orientation preserving voxel spacing `(sx, sy, sz)` in mm, HU-windowed (`[-100, 200]`), and segmented via (a) a classical HU + Gaussian smoothing + spherical closing + largest-component baseline, (b) an Apache-2.0 `TotalSegmentator` wrapper (`-ta total -rs liver`), or (c) an ImageNet-pretrained ResNet-34 U-Net (`0.5 BCE + 0.5 Dice`) with strict patient-wise splits.
2. **Watertight Mesh & Two-Part Mold (`mesh.py`, `mold.py`)**: Binary masks are padded, meshed via marching cubes with physical spacing, Taubin-smoothed, scaled (e.g., `0.7x`), and checked for watertightness and `< 3%` volume error. OpenCASCADE (`OCP`) sews the STL into a closed BRep solid, boolean-subtracts it from a walled block, splits at mid-Z, and adds a pour sprue, two high-point air vents, and four corner alignment pins/sockets.
3. **Hyperelastic Fitting & Recipe BayesOpt (`materials/`)**: Uniaxial Neo-Hookean, Mooney-Rivlin, and 1-term Ogden models are fit via `scipy.optimize.least_squares` with Jacobian parameter standard errors, condition-number identifiability warnings, and 5-fold cross-validation (`R²`, `RMSE`). A Matern-5/2 + `WhiteKernel` Gaussian process predicts cured modulus ± 1σ and selects recipes minimizing `|mu(x) - T| - kappa * sigma(x)`, refusing to fit fewer than `8` rows.
4. **Needle-Force ML & Ultrasound Acoustics (`needle/`, `imaging/`)**: Multi-layer force-depth traces with domain-randomized layer thicknesses, lognormal stiffness multipliers, and noise are split strictly by `trace_id`. Sliding-window classifiers (excluding `depth_mm` to prevent positional leakage) and whole-trace stiffness regressors are evaluated from simple linear baselines up to `HistGradientBoosting`. A simplified B-mode simulator models attenuation, speckle, and `1540 / c` axial depth distortion.

![PhantomForge Pipeline](figures/pipeline_overview.png)

---

## 4. Experiments (Real Clinical LiTS CT & SYNTHETIC Downstream Benchmarks)

### 4.1 Real Clinical CT Segmentation on LiTS (REAL DATA, Kaggle `Tesla T4`)
From `51` paired volumes in Kaggle LiTS (`andrewmvd/liver-tumor-segmentation`, **CC BY-NC-ND 4.0**), `30` cases (`seed=42`) were split strictly at the patient level into `24` training and `6` held-out validation patients (`cases 27, 7, 46, 38, 50, 17`). All three methods were evaluated in 3D at native volume resolution (Table 1A).

**Table 1A — Real Clinical CT Liver Segmentation on Held-Out LiTS Patients (`n=6`, REAL DATA)**

| Method | 3D Dice (mean ± std) | HD95 mm (mean ± std) | Per-Case Range & Notes |
| --- | ---: | ---: | --- |
| `classical_hu` | `0.2425 ± 0.1420` | `229.12 ± 87.79` | Fails on real CT (`0.069–0.452`) due to overlapping soft-tissue HU |
| `totalsegmentator_fast` | `0.6408 ± 0.3570` | `56.90 ± 60.15` | High on cases 27, 7, 17 (`0.958–0.961`), lower on 46, 38, 50 (`0.251–0.461`) |
| `unet_resnet34_finetuned` | **`0.8390 ± 0.2856`** | **`18.74 ± 40.00`** | `0.9096–0.9720` (`2.00–3.12 mm` HD95) on 5/6 patients; outlier failure on case 50 (`0.2581`) |

![Real LiTS CT Segmentation](figures/lits_seg_comparison.png)

### 4.2 Synthetic CT Segmentation, Mesh, and Mold Fidelity (SYNTHETIC)
Across a synthetic abdominal CT phantom (`80×80×56`, `1.5 mm` isotropic spacing, containing body fat `-100 HU`, soft tissue `30 HU`, liver `65 HU`, internal tumour `40 HU`, contrast vessel `160 HU`, and bone `400 HU`), classical HU segmentation maintains high overlap under moderate noise and degrades monotonically as noise increases (Table 1B). On a `Tesla T4` GPU (`runs/2026-12-04/syn_seg_summary.json`), a patient-disjoint ResNet-34 U-Net (`smp 0.6.0`, `monai 1.6.2`) achieves **3D Dice = `0.9519`** (`HD95 = 1.50 mm`), whereas pretrained `TotalSegmentator --fast` returns an empty liver mask (`Dice = 0.0`) on the stylized 96-voxel synthetic ellipsoid—highlighting the need for real anatomical FOVs (Table 1A) when evaluating pretrained medical models.

**Table 1B — Classical CT segmentation on synthetic phantom (`make paper`, SYNTHETIC)**

| Dataset (SYNTHETIC) | Method | 3D Dice | HD95 (mm) |
| --- | --- | ---: | ---: |
| `synthetic_ct_noise_2HU` | `classical_hu` | 0.9931 | 0.0 |
| `synthetic_ct_noise_8HU` | `classical_hu` | 0.9916 | 0.0 |
| `synthetic_ct_noise_20HU` | `classical_hu` | 0.9827 | 1.5 |
| `synthetic_ct_noise_35HU` | `classical_hu` | 0.9634 | 1.5 |

For the `8 HU` segmented mask at `scale = 0.7`, marching cubes + Taubin smoothing produces a watertight `6368`-face STL (`10.592 mL`, `0.699%` volume error vs scaled mask), and OpenCASCADE two-part mold generation produces watertight `mold_top.stl` and `mold_bottom.stl` with **`0.0%` cavity volume error** (`10.592 mL`).

![Synthetic CT Segmentation](figures/ct_seg_synthetic.png)

### 4.2 Hyperelastic Material Fitting (SYNTHETIC)
Evaluated on synthetic uniaxial Mooney-Rivlin data (`C10 = 22.0 kPa`, `C01 = 5.0 kPa`, `lam in [1.02, 2.8]`, `0.6 kPa` Gaussian noise), Mooney-Rivlin accurately recovers both parameters within `< 2%` while achieving the lowest 5-fold CV RMSE (Table 2). Ogden achieves comparable CV `R²` (`0.9997`) but triggers an automatic identifiability warning (`cond = 5954.3`).

**Table 2 — 5-fold cross-validated hyperelastic model comparison (`make paper`, SYNTHETIC)**

| Model | Train `R²` | 5-Fold CV `R²` | CV RMSE (kPa) | Cond. # | Estimated Parameters ± SE | Warning |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `neo-hookean` | 0.9977 | 0.9976 | 1.676 | 1.0 | `mu = 48.55 ± 0.15 kPa` | — |
| `mooney-rivlin` | 0.9998 | 0.9998 | 0.498 | 166.0 | `c10 = 22.04 ± 0.10`, `c01 = 4.94 ± 0.22 kPa` | — |
| `ogden` | 0.9998 | 0.9997 | 0.554 | 5954.3 | `mu = 51.66 ± 0.17 kPa`, `alpha = 1.86 ± 0.01` | Identifiability warning |

![Hyperelastic Fits](figures/hyperelastic_fits.png)

### 4.3 Gaussian-Process Recipe Bayesian Optimization (SYNTHETIC)
On a synthetic 2D formulation response (`softener_pct`, `cure_temp_c`) targeting `8.0 kPa` across `10` random seeds starting from `8` initial batches, GP Bayesian optimization reaches a median absolute error of **`0.076 kPa`** (IQR `0.109 kPa`) by batch 18, compared to **`1.882 kPa`** (IQR `1.287 kPa`) for uniform random search.

![GP Calibration](figures/gp_pred_vs_true.png)
![Recipe BayesOpt Convergence](figures/recipe_bo_convergence.png)

### 4.4 Needle-Insertion Force ML & Ultrasound Speed-of-Sound Shift (SYNTHETIC)
Evaluated on `100` held-out synthetic traces after training on `300` disjoint traces (without `depth_mm` features), `HistGradientBoostingClassifier` improves macro-F1 from `0.205` (majority) and `0.700` (logistic regression) to **`0.830`** (`accuracy = 0.859`), and `HistGradientBoostingRegressor` improves liver stiffness `R²` to **`0.944`** (`MAE = 1.49 kPa`, Table 3). In simulated B-mode ultrasound (`true_depth = 4.50 cm`), pure silicone (`1000 m/s`) shifts the displayed lesion depth to **`6.93 cm`** (`+54%` axial error vs `4.50 cm` at `1540 m/s`).

**Table 3 — Needle-insertion ML on trace-disjoint held-out splits (`make paper`, SYNTHETIC)**

| Task | Model | Primary Metrics (SYNTHETIC) |
| --- | --- | --- |
| Layer classification (4 classes) | `majority_class` | `acc = 0.695`, `macro-F1 = 0.205` |
| Layer classification (4 classes) | `logistic_regression` | `acc = 0.797`, `macro-F1 = 0.700` |
| Layer classification (4 classes) | `hist_gradient_boosting` | `acc = 0.859`, `macro-F1 = 0.830` |
| Stiffness regression (`E_liver`) | `ridge` | `MAE = 2.07 kPa`, `R² = 0.900` |
| Stiffness regression (`E_liver`) | `hist_gradient_boosting` | `MAE = 1.49 kPa`, `R² = 0.944` |

![Needle Force Trace](figures/needle_force_trace.png)
![Ultrasound Silicone Shift](figures/ultrasound_silicone.png)

---

## 5. Discussion and Limitations
- **Real CT failure modes & synthetic vs. measured gap**: On real LiTS CTs, classical HU thresholding collapses (`0.2425` Dice), and even fine-tuned ResNet-34 U-Net (`0.8390 ± 0.2856`) and TotalSegmentator `--fast` (`0.6408 ± 0.3570`) both drop on outlier anatomy (`case 50`, `~0.25` Dice), underscoring why per-case visual QC (e.g., 3D Slicer) remains necessary before mold printing. Downstream mechanical, recipe BO, needle-force, and ultrasound results are **SYNTHETIC**; **sim-to-real transfer is not guaranteed** without physical casting, ASTM D412/D575 testing, and benchtop force/ultrasound measurements.
- **Acoustic vs. mechanical trade-off**: Unmodified silicone (`~1000 m/s`) matches soft-tissue static elasticity better than its acoustic wave speed (`1540 m/s`); ultrasound validation phantoms should use agar/gelatin/PVA cryogels or acoustically doped matrices.
- **CAD & clinical scope**: Two-part rigid molds assume demoldable geometry; internal vascular phantoms require sacrificial PVA/wax cores. PhantomForge is strictly for research and training, not clinical diagnosis or treatment.

## 6. Conclusion
PhantomForge unifies CT segmentation, watertight STL meshing, parametric OpenCASCADE mold design, uncertainty-aware hyperelastic/GP material modeling, and leakage-free needle-force ML in one tested repository (`pytest` + `make paper`). Real-data LiTS training (`experiments/train_lits_colab.py`) and lab CSV templates (`docs/materials_template.csv`, `docs/needle_template.csv`) make the pipeline ready for supervised wet-lab validation.

## References & Licenses
1. Bilic, P., Christ, P. F., Vorontsov, E., et al. (2023). The Liver Tumor Segmentation Benchmark (LiTS). *Medical Image Analysis*, 84, 102680 (`arXiv:1901.04056`, **CC BY-NC-ND 4.0**).
2. Wasserthal, J., et al. TotalSegmentator (`github.com/wasserth/TotalSegmentator`, **Apache-2.0** for `total` task).
3. MONAI Consortium (`github.com/Project-MONAI/MONAI`, **Apache-2.0**); `segmentation_models_pytorch` (**MIT**); `trimesh` (**MIT**); `CadQuery` / `cadquery-ocp` (**Apache-2.0**).
