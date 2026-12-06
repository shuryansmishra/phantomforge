# PhantomForge Data Guide

**Do NOT commit patient scans, `.nii*` files, or Kaggle credentials into git.**

## 1. Synthetic Quickstart Data (Zero Downloads)
`make demo` and `pytest` run entirely on clearly labelled **synthetic** NIfTI-compatible CT arrays, stress-strain curves, and needle-insertion traces generated deterministically from `configs/default.yaml`.

## 2. Real Public CT Data: LiTS (via Kaggle on Google Colab)
- **Dataset slug**: `andrewmvd/liver-tumor-segmentation`
- **Contents**: 131 abdominal CT volumes (`volume-*.nii`) and masks (`segmentation-*.nii`; `0` background, `1` liver, `2` tumour), ~30–40 GB uncompressed.
- **License**: **CC BY-NC-ND 4.0** (Attribution, NonCommercial, NoDerivatives). Research and learning only.
- **Mandatory Citation**:
  > Bilic, P., Christ, P. F., Vorontsov, E., et al. (2023). The Liver Tumor Segmentation Benchmark (LiTS). *Medical Image Analysis*, 84, 102680. (arXiv:1901.04056)

### Download Helper (Run on Colab, Not Laptop)
Configure `KAGGLE_USERNAME` and `KAGGLE_KEY` via Colab Secrets or environment variables (never store tokens in repo files):
```bash
python data/scripts/download_lits.py --out /content/data/lits
```
