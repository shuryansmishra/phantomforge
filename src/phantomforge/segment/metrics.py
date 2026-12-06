"""3D volumetric and surface-distance metrics (Dice, HD95 in mm, physical volume in mL)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def dice_3d(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute 3D Sorensen-Dice coefficient ``2|A ∩ B| / (|A| + |B|)``."""
    a = pred > 0
    b = gt > 0
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0
    inter = int((a & b).sum())
    return float(2.0 * inter / denom)


def hd95_mm(pred: np.ndarray, gt: np.ndarray, spacing_mm: tuple[float, float, float]) -> float:
    """Compute bidirectional 95th-percentile Hausdorff distance (mm) using physical voxel spacing.

    Evaluates boundary-to-boundary Euclidean distances so worst-case surface errors are captured.
    """
    a = pred > 0
    b = gt > 0
    if not a.any() and not b.any():
        return 0.0
    if not a.any() or not b.any():
        return float("nan")

    surf_a = a ^ ndi.binary_erosion(a)
    surf_b = b ^ ndi.binary_erosion(b)
    if not surf_a.any():
        surf_a = a
    if not surf_b.any():
        surf_b = b

    dist_to_b = ndi.distance_transform_edt(~b, sampling=spacing_mm)[surf_a]
    dist_to_a = ndi.distance_transform_edt(~a, sampling=spacing_mm)[surf_b]
    all_dists = np.concatenate([dist_to_b, dist_to_a])
    return float(np.percentile(all_dists, 95))


def volume_ml(mask: np.ndarray, spacing_mm: tuple[float, float, float]) -> float:
    """Compute physical organ mask volume in millilitres (1 mL = 1000 mm^3)."""
    voxel_vol_mm3 = float(np.prod(spacing_mm))
    return float((mask > 0).sum() * voxel_vol_mm3 / 1000.0)
