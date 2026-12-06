# PhantomForge

> **Research and learning only — not a medical device, not clinical advice.**

An open, reproducible, ML-assisted Python pipeline that converts 3D CT scans into watertight organ meshes, parametric two-part silicone casting molds, hyperelastic material fits, uncertainty-aware silicone recipe recommendations, and needle-insertion force ML benchmarks.

![PhantomForge Pipeline](paper/figures/pipeline_overview.png)

## What It Does
1. **CT I/O & Resampling** (`phantomforge.io`): Canonical RAS NIfTI loading, voxel-spacing preservation, isotropic resampling, HU windowing, and a deterministic synthetic abdominal CT generator (`synthetic=True`).
2. **CT Segmentation** (`phantomforge.segment`): Classical HU-window baseline (`segment_classical`), 3D Dice & HD95 (mm) metrics, an Apache-2.0 `TotalSegmentator` (`total` task) wrapper, and a patient-wise ResNet-34 U-Net pipeline ([Kaggle notebook](notebooks/PhantomForge_Kaggle_LiTS.ipynb), [Colab script](experiments/train_lits_colab.py)).
3. **Mesh & Parametric Two-Part Mold** (`phantomforge.mesh`, `phantomforge.mold`): Marching cubes with physical voxel spacing, Taubin smoothing, watertight STL export, and OpenCASCADE (`cadquery-ocp`) two-part mold generation (`mold_top.stl`, `mold_bottom.stl`) with cavity volume verification, pour sprue, air vents, and alignment pins/sockets.
4. **Hyperelastic Material Fitting & Recipe BayesOpt** (`phantomforge.materials`): Nonlinear least-squares fitting for Neo-Hookean, Mooney-Rivlin, and Ogden models with parameter standard errors, Jacobian identifiability checks, K-fold CV, Prony viscoelastic relaxation, and a Matern-5/2 Gaussian-process Bayesian optimizer (refusing `< 8` measured rows).
5. **Needle-Force ML & Ultrasound Acoustics** (`phantomforge.needle`, `phantomforge.imaging`): Domain-randomized needle-force trace simulator (`synthetic=True`), strict trace-wise layer classification & stiffness regression (without `depth_mm` leakage), and synthetic B-mode ultrasound demonstrating the `1000 m/s` silicone vs `1540 m/s` tissue depth distortion.

## Interactive Tools & Links
- **Live Streamlit Web App**: `https://phantomforge-shuryans.streamlit.app` (upload custom stress-strain/recipe CSVs and STL meshes, inspect real LiTS results)
- **Live Showcase Portal (GitHub Pages)**: `https://shuryansmishra.github.io/phantomforge/web/index.html`
- **Live Browser Teaching Simulator**: `https://shuryansmishra.github.io/phantomforge/web/phantom_lab.html`
- **Executed Kaggle LiTS Run**: `https://www.kaggle.com/code/shuryans/notebook7519f9dcc6`
- **Technical Mini-Paper**: [paper/paper.md](paper/paper.md)

## Quickstart (Zero Downloads, Synthetic Data)
```bash
make setup    # creates .venv (Python 3.11) and installs pinned dependencies
make test     # runs pytest unit & end-to-end tests
make demo     # runs the full pipeline end-to-end on SYNTHETIC data
make paper    # regenerates all figures & tables in paper/
make ui       # launches interactive Streamlit web app at http://localhost:8501
```

Or invoke individual CLI commands directly:
```bash
phantomforge demo
phantomforge segment --input ct.nii.gz --method classical --out mask.nii.gz
phantomforge mesh --mask mask.nii.gz --scale 0.7 --out liver.stl
phantomforge mold --mesh liver.stl --wall 15 --out molds/
phantomforge fit --data outputs/demo/synthetic_stress_strain.csv --model mooney-rivlin
phantomforge recipe --target-kpa 8 --data docs/materials_template.csv
phantomforge needle --simulate 400 --train
```

## Using Real Data (Kaggle / Google Colab GPU)
Heavy GPU training and the **Kaggle LiTS** dataset (`andrewmvd/liver-tumor-segmentation`, **CC BY-NC-ND 4.0**) run on Kaggle or Google Colab GPUs rather than local CPU:
1. Run [notebooks/PhantomForge_Kaggle_LiTS.ipynb](notebooks/PhantomForge_Kaggle_LiTS.ipynb) on Kaggle GPU (`T4 x2` / `P100`) with `andrewmvd/liver-tumor-segmentation` attached, or run [experiments/train_lits_colab.py](experiments/train_lits_colab.py) on Colab T4 with Kaggle credentials configured in Colab Secrets/env.
2. For real bench measurements, use the CSV templates in [docs/materials_template.csv](docs/materials_template.csv) and [docs/needle_template.csv](docs/needle_template.csv) alongside the lab reference protocols in [docs/lab_protocols/](docs/lab_protocols/).

## Key Results (Real LiTS Clinical CT + Synthetic Downstream Benchmarks)
> **Strict separation**: Real clinical CT results are from Kaggle LiTS (`Tesla T4`); downstream mold/material/needle/ultrasound benchmarks below are clearly labelled **SYNTHETIC** (`synthetic=True`) pending physical lab validation.

- **Real Kaggle LiTS CT Segmentation** (`30` patients, `24` train / `6` held-out val, `Tesla T4`):
  - **Fine-tuned ResNet-34 U-Net**: 3D Dice = **`0.8390 ± 0.2856`**, HD95 = **`18.74 ± 40.00 mm`** (`0.9096–0.9720` Dice on 5/6 patients; `0.2581` on outlier `case 50`).
  - **TotalSegmentator (`--fast`, Apache-2.0)**: 3D Dice = `0.6408 ± 0.3570`, HD95 = `56.90 ± 60.15 mm`.
  - **Classical HU baseline**: 3D Dice = `0.2425 ± 0.1420`, HD95 = `229.12 ± 87.79 mm`.
- **Classical CT segmentation** (`SYNTHETIC`, `8 HU` noise): 3D Dice = `0.9916`, HD95 = `0.0 mm` (degrading to `0.9634` Dice / `1.5 mm` HD95 at `35 HU` noise).
- **STL mesh & two-part mold** (`scale = 0.7`, `SYNTHETIC`): watertight `6368`-face mesh (`10.592 mL`, `0.699%` error vs mask); watertight top/bottom mold halves (`0.0%` CAD cavity error vs mesh).
- **Hyperelastic fit** (`lam <= 2.8`, `0.6 kPa` noise, `SYNTHETIC`): Mooney-Rivlin recovers `C10 = 22.04 ± 0.10 kPa`, `C01 = 4.94 ± 0.22 kPa` (truth `22.0, 5.0`), 5-fold CV `R² = 0.9998`; Ogden triggers identifiability warning (`cond = 5954.3`).
- **Recipe BayesOpt** (`target = 8.0 kPa`, 10 seeds, `SYNTHETIC`): median error at batch 18 = `0.076 kPa` (BO) vs `1.882 kPa` (random search).
- **Needle-force ML** (`300` train / `100` test traces, trace-wise split, `SYNTHETIC`): HistGBT layer accuracy = `0.859`, macro-F1 = `0.830` (vs majority `0.205`, logistic `0.700`); stiffness regression `MAE = 1.49 kPa`, `R² = 0.944`.
- **Ultrasound speed-of-sound shift** (`SYNTHETIC`): pure silicone (`1000 m/s`) stretches a `4.50 cm` lesion to `6.93 cm` displayed depth (`+54%` axial distortion).

## Limitations
- **Real CT failure modes & synthetic vs. real gap**: Both U-Net and TotalSegmentator failed on one outlier LiTS scan (`case 50`, `~0.25` Dice), underscoring the need for visual mask review before mold fabrication. Downstream physical benchmarks are synthetic; **sim-to-real transfer is not guaranteed** without physical casting, ASTM D412/D575 mechanical tests, and real force/ultrasound measurements.
- **Acoustics**: Pure silicone (`~1000 m/s`) is unsuitable for accurate B-mode depth mapping without dopants or hydrogel/SEBS alternatives (`~1540 m/s`).
- **CAD**: Two-part parting assumes demoldable geometry; internal vascular trees require lost-core (PVA/wax) tooling.

## Licenses & Citations
See [docs/licenses.md](docs/licenses.md) for full dependency and dataset license notes:
- Codebase: **MIT** (`LICENSE`).
- LiTS dataset (`andrewmvd/liver-tumor-segmentation`): **CC BY-NC-ND 4.0** — cite Bilic et al. (2023), *Medical Image Analysis*, 84:102680 (`arXiv:1901.04056`).
- `TotalSegmentator`: **Apache-2.0** for the default `total` task used here.
- `siatsyx/ct2usforkidneyseg` (**GPL-2.0**) is intentionally excluded from the core codebase.
