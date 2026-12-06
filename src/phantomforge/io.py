"""Medical image I/O, spacing-preserving resampling, HU windowing, and synthetic CT generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class CTVolume:
    """3D CT volume container carrying physical voxel spacing (mm) and provenance flag.

    CT values are Hounsfield Units (HU) where air ≈ -1000, water = 0, and soft tissue ≈ 30..70.
    Spacing (sx, sy, sz) in mm must travel with the array so downstream meshes keep true scale.
    """

    data: np.ndarray
    spacing_mm: tuple[float, float, float]
    affine: np.ndarray | None = None
    synthetic: bool = False


def make_affine(spacing_mm: tuple[float, float, float]) -> np.ndarray:
    """Construct a diagonal RAS NIfTI affine matrix from voxel spacing in mm."""
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = float(spacing_mm[0])
    affine[1, 1] = float(spacing_mm[1])
    affine[2, 2] = float(spacing_mm[2])
    return affine


def load_nifti(path: Path, *, synthetic: bool = False) -> CTVolume:
    """Load a NIfTI volume in closest canonical (RAS) orientation and preserve voxel spacing.

    Reorienting via ``as_closest_canonical`` prevents axis flips when comparing masks across tools.
    """
    img = nib.as_closest_canonical(nib.load(str(path)))
    arr = img.get_fdata(dtype=np.float32)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return CTVolume(data=arr, spacing_mm=zooms, affine=img.affine.copy(), synthetic=synthetic)


def save_nifti(volume: CTVolume, path: Path, *, dtype: np.dtype = np.float32) -> Path:
    """Save a 3D volume or mask to NIfTI (.nii/.nii.gz) with an explicit spacing-preserving affine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = volume.affine if volume.affine is not None else make_affine(volume.spacing_mm)
    img = nib.Nifti1Image(volume.data.astype(dtype), affine)
    img.header.set_zooms(volume.spacing_mm)
    nib.save(img, str(path))
    return path


def load_dicom_series(dicom_dir: Path) -> CTVolume:
    """Load a DICOM slice directory via optional SimpleITK, failing gracefully if absent.

    SimpleITK preserves DICOM slice thickness and pixel spacing without manual tag assembly.
    """
    try:
        import SimpleITK as sitk  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "SimpleITK is required for DICOM loading (`pip install SimpleITK`); use NIfTI (.nii.gz) otherwise."
        ) from exc

    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(str(dicom_dir))
    if not names:
        raise FileNotFoundError(f"No DICOM series found in {dicom_dir}")
    reader.SetFileNames(names)
    image = sitk.DICOMOrient(reader.Execute(), "RAS")
    # SimpleITK array order is (z, y, x); transpose to (x, y, z) to match nibabel canonical order.
    arr = np.transpose(sitk.GetArrayFromImage(image).astype(np.float32), (2, 1, 0))
    spacing = tuple(float(s) for s in image.GetSpacing()[:3])
    return CTVolume(data=arr, spacing_mm=spacing, affine=make_affine(spacing), synthetic=False)


def resample_volume(
    volume: CTVolume,
    target_spacing_mm: tuple[float, float, float] = (1.5, 1.5, 1.5),
    *,
    is_mask: bool = False,
) -> CTVolume:
    """Resample a 3D volume to target isotropic spacing (mm) using spline or nearest-neighbor zoom.

    Preserves real-world organ dimensions before 3D segmentation or marching-cubes export.
    """
    factors = tuple(s / t for s, t in zip(volume.spacing_mm, target_spacing_mm, strict=True))
    order = 0 if is_mask else 1
    resampled = ndi.zoom(volume.data.astype(np.float32), zoom=factors, order=order)
    if is_mask:
        resampled = (resampled > 0.5).astype(np.uint8)
    actual_spacing = tuple(
        float(volume.spacing_mm[i] * volume.data.shape[i] / max(resampled.shape[i], 1))
        for i in range(3)
    )
    return CTVolume(
        data=resampled,
        spacing_mm=actual_spacing,
        affine=make_affine(actual_spacing),
        synthetic=volume.synthetic,
    )


def window_hu(arr: np.ndarray, hu_low: float = -100.0, hu_high: float = 200.0) -> np.ndarray:
    """Clip CT Hounsfield Units to ``[hu_low, hu_high]`` and scale linearly into ``[0, 1]``."""
    if hu_high <= hu_low:
        raise ValueError(f"hu_high ({hu_high}) must exceed hu_low ({hu_low})")
    return np.clip((arr.astype(np.float32) - hu_low) / (hu_high - hu_low), 0.0, 1.0)


def _ellipsoid_mask(
    grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
) -> np.ndarray:
    x, y, z = grid
    cx, cy, cz = center
    rx, ry, rz = radii
    return (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2) <= 1.0


def generate_synthetic_ct(
    shape: tuple[int, int, int] = (96, 96, 64),
    spacing_mm: tuple[float, float, float] = (1.5, 1.5, 1.5),
    noise_std_hu: float = 8.0,
    seed: int = 42,
) -> tuple[CTVolume, CTVolume]:
    """Generate a synthetic abdominal CT volume (SYNTHETIC) and paired liver ground-truth mask.

    Includes air (-1000 HU), fat (-100 HU), soft tissue (30 HU), liver (65 HU), tumour (40 HU),
    contrast vessel (160 HU), and spine/bone (400 HU) with additive Gaussian scanner noise.
    """
    nx, ny, nz = shape
    grid = np.meshgrid(
        np.arange(nx, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nz, dtype=np.float32),
        indexing="ij",
    )

    hu = np.full(shape, -1000.0, dtype=np.float32)
    body = _ellipsoid_mask(grid, (nx * 0.5, ny * 0.5, nz * 0.5), (nx * 0.44, ny * 0.34, nz * 0.44))
    visceral = _ellipsoid_mask(
        grid, (nx * 0.5, ny * 0.5, nz * 0.5), (nx * 0.39, ny * 0.29, nz * 0.40)
    )
    liver = _ellipsoid_mask(
        grid, (nx * 0.37, ny * 0.47, nz * 0.50), (nx * 0.18, ny * 0.14, nz * 0.24)
    )
    tumour = _ellipsoid_mask(
        grid, (nx * 0.33, ny * 0.45, nz * 0.50), (nx * 0.055, ny * 0.055, nz * 0.08)
    )
    vessel = _ellipsoid_mask(
        grid, (nx * 0.42, ny * 0.50, nz * 0.50), (nx * 0.03, ny * 0.03, nz * 0.16)
    )
    spine = _ellipsoid_mask(
        grid, (nx * 0.50, ny * 0.72, nz * 0.50), (nx * 0.06, ny * 0.06, nz * 0.42)
    )

    hu[body] = -100.0
    hu[visceral] = 30.0
    hu[liver] = 65.0
    # Tumour and vessel sit inside liver parenchyma for realistic segmentation holes/artifacts.
    hu[liver & tumour] = 40.0
    hu[liver & vessel] = 160.0
    hu[spine] = 400.0

    if noise_std_hu > 0:
        rng = np.random.default_rng(seed)
        hu = hu + rng.normal(0.0, noise_std_hu, size=shape).astype(np.float32)

    affine = make_affine(spacing_mm)
    ct_vol = CTVolume(data=hu, spacing_mm=spacing_mm, affine=affine, synthetic=True)
    gt_vol = CTVolume(
        data=liver.astype(np.uint8), spacing_mm=spacing_mm, affine=affine, synthetic=True
    )
    return ct_vol, gt_vol
