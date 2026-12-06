"""Milestone M2 tests: classical segmentation accuracy and 3D Dice/HD95 metrics."""

import numpy as np

from phantomforge.io import generate_synthetic_ct
from phantomforge.segment.classical import segment_classical
from phantomforge.segment.metrics import dice_3d, hd95_mm, volume_ml


def test_classical_segmentation_clean_and_noise_degradation() -> None:
    ct_clean, gt = generate_synthetic_ct(
        shape=(80, 80, 56), spacing_mm=(1.5, 1.5, 1.5), noise_std_hu=2.0, seed=42
    )
    pred_clean = segment_classical(
        ct_clean.data, hu_low=45.0, hu_high=95.0, smooth_sigma=0.8, closing_radius=2
    )
    d_clean = dice_3d(pred_clean, gt.data)
    h_clean = hd95_mm(pred_clean, gt.data, ct_clean.spacing_mm)
    assert d_clean > 0.90, f"Expected Dice > 0.90 on clean synthetic CT, got {d_clean:.3f}"
    assert np.isfinite(h_clean) and h_clean < 5.0

    ct_noisy, _ = generate_synthetic_ct(
        shape=(80, 80, 56), spacing_mm=(1.5, 1.5, 1.5), noise_std_hu=45.0, seed=42
    )
    pred_noisy = segment_classical(
        ct_noisy.data, hu_low=45.0, hu_high=95.0, smooth_sigma=0.0, closing_radius=0, fill_holes=False
    )
    d_noisy = dice_3d(pred_noisy, gt.data)
    assert d_noisy < d_clean, f"Expected noisy Dice ({d_noisy:.3f}) < clean Dice ({d_clean:.3f})"


def test_metrics_edge_cases_and_spacing() -> None:
    a = np.zeros((16, 16, 16), dtype=np.uint8)
    a[4:12, 4:12, 4:12] = 1
    assert dice_3d(a, a) == 1.0
    assert hd95_mm(a, a, (1.0, 1.0, 1.0)) == 0.0
    assert np.isclose(volume_ml(a, (2.0, 2.0, 2.0)), (8**3) * 8.0 / 1000.0)

    empty = np.zeros_like(a)
    assert np.isnan(hd95_mm(a, empty, (1.0, 1.0, 1.0)))
