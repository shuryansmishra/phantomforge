"""Milestone M1 tests: NIfTI I/O spacing preservation, resampling, windowing, and synthetic CT."""

from pathlib import Path

import numpy as np

from phantomforge.io import (
    generate_synthetic_ct,
    load_nifti,
    resample_volume,
    save_nifti,
    window_hu,
)


def test_synthetic_ct_hu_and_provenance() -> None:
    ct, gt = generate_synthetic_ct(shape=(64, 64, 48), spacing_mm=(1.2, 1.5, 2.0), noise_std_hu=0.0)
    assert ct.synthetic is True
    assert gt.synthetic is True
    assert ct.spacing_mm == (1.2, 1.5, 2.0)
    # Air corner, liver core, spine bone check
    assert np.isclose(ct.data[0, 0, 0], -1000.0)
    assert np.any(np.isclose(ct.data[gt.data > 0], 65.0))
    assert np.any(np.isclose(ct.data, 400.0))
    assert np.any(np.isclose(ct.data[gt.data > 0], 160.0))


def test_nifti_roundtrip_preserves_spacing(tmp_path: Path) -> None:
    ct, gt = generate_synthetic_ct(shape=(48, 48, 32), spacing_mm=(1.25, 1.25, 2.5), seed=7)
    ct_path = tmp_path / "synthetic_ct.nii.gz"
    gt_path = tmp_path / "synthetic_gt.nii.gz"
    save_nifti(ct, ct_path)
    save_nifti(gt, gt_path, dtype=np.uint8)

    loaded_ct = load_nifti(ct_path, synthetic=True)
    loaded_gt = load_nifti(gt_path, synthetic=True)
    assert np.allclose(loaded_ct.spacing_mm, (1.25, 1.25, 2.5), atol=1e-4)
    assert np.allclose(loaded_gt.spacing_mm, (1.25, 1.25, 2.5), atol=1e-4)
    assert np.allclose(loaded_ct.data, ct.data, atol=1e-3)
    assert np.array_equal((loaded_gt.data > 0.5), (gt.data > 0.5))


def test_resample_preserves_physical_extent() -> None:
    ct, _ = generate_synthetic_ct(shape=(40, 40, 20), spacing_mm=(1.0, 1.0, 2.0), noise_std_hu=0.0)
    resampled = resample_volume(ct, target_spacing_mm=(2.0, 2.0, 2.0))
    orig_extent = np.array(ct.data.shape) * np.array(ct.spacing_mm)
    new_extent = np.array(resampled.data.shape) * np.array(resampled.spacing_mm)
    assert np.allclose(orig_extent, new_extent, atol=1e-3)


def test_window_hu_bounds() -> None:
    arr = np.array([-1000.0, -100.0, 50.0, 200.0, 400.0], dtype=np.float32)
    win = window_hu(arr, hu_low=-100.0, hu_high=200.0)
    assert np.allclose(win, [0.0, 0.0, 0.5, 1.0, 1.0])
