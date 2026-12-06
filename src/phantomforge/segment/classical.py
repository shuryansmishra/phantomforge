"""Classical HU-window segmentation baseline with smoothing, closing, and component selection."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _ball_structure(radius: int) -> np.ndarray:
    if radius <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    coords = np.arange(-radius, radius + 1)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    return (x**2 + y**2 + z**2) <= radius**2


def segment_classical(
    ct_hu: np.ndarray,
    *,
    hu_low: float = 45.0,
    hu_high: float = 95.0,
    smooth_sigma: float = 1.0,
    closing_radius: int = 2,
    fill_holes: bool = True,
    keep_largest: bool = True,
    seed_ijk: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Segment a target soft-tissue organ via Gaussian smoothing, HU windowing, and morphology.

    Closing + hole filling bridges lower-HU lesions or contrast vessels inside the liver capsule.
    """
    vol = ct_hu.astype(np.float32)
    if smooth_sigma > 0:
        vol = ndi.gaussian_filter(vol, sigma=smooth_sigma)

    mask = (vol >= hu_low) & (vol <= hu_high)
    if closing_radius > 0:
        mask = ndi.binary_closing(mask, structure=_ball_structure(closing_radius))
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)

    labels, n_comp = ndi.label(mask)
    if n_comp == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    if seed_ijk is not None:
        seed_label = int(labels[seed_ijk])
        if seed_label > 0:
            return (labels == seed_label).astype(np.uint8)

    if keep_largest and n_comp > 1:
        sizes = ndi.sum(mask, labels, index=range(1, n_comp + 1))
        best_label = int(np.argmax(sizes)) + 1
        mask = labels == best_label

    return mask.astype(np.uint8)
