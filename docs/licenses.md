# Licenses & Compliance Notes (`docs/licenses.md`)

Verified on **2026-12-04** (see `../../docs/research/phantomforge_tools_and_datasets.md`).

| Component | License | Implications for PhantomForge |
| --- | --- | --- |
| PhantomForge codebase | MIT | Permissive open-source; research and educational use only (not a medical device). |
| `numpy`, `scipy`, `pandas`, `scikit-learn`, `scikit-image`, `nibabel`, `trimesh`, `segmentation_models_pytorch`, `typer`, `pyyaml`, `networkx` | BSD / MIT / PSF | Permissive; preserve copyright notices. |
| `MONAI`, `nnUNet`, `CadQuery`, `streamlit` | Apache-2.0 | Permissive with patent grant and NOTICE preservation. |
| `TotalSegmentator` (`total` task) | Apache-2.0 | Core code and `total` task are open. Specialized subtasks (`appendicular_bones`, `tissue_types`, `heartchambers_highres`, `face`) require a separate non-commercial academic license (`totalseg_set_license`); PhantomForge restricts default calls to `total`. |
| `3D Slicer` | 3D Slicer License | External visualization tool only; not bundled in repo. |
| Kaggle LiTS (`andrewmvd/liver-tumor-segmentation`) | CC BY-NC-ND 4.0 | Non-commercial, no redistribution of raw/modified NIfTI files in git; cite Bilic et al. (2023) *MedIA* 84:102680. |
| MSD Task 03 Liver (`Task03_Liver.tar`) | CC BY-SA 4.0 | Attribution-ShareAlike; open S3 mirror (`msd-for-monai.s3-us-west-2.amazonaws.com`); cite Antonelli et al. (2022) *Nature Communications* 13:4128. |
| Kaggle `siatsyx/ct2usforkidneyseg` | GPL-2.0 | **Excluded from PhantomForge** to avoid copyleft license obligations on MIT/Apache-2.0 pipeline code. |
