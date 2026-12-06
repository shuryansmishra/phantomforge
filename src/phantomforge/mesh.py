"""Convert 3D binary organ masks into smoothed, watertight STL surface meshes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from skimage import measure

from phantomforge.segment.metrics import volume_ml


@dataclass(frozen=True)
class MeshReport:
    """Summary metrics for a generated organ surface mesh."""

    mesh: trimesh.Trimesh
    faces: int
    vertices: int
    is_watertight: bool
    mask_volume_ml: float
    mesh_volume_ml: float
    volume_error_pct: float
    extents_mm: tuple[float, float, float]
    stl_path: Path | None = None


def mask_to_mesh(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    out_path: Path | None = None,
    scale: float = 1.0,
    taubin_iterations: int = 15,
) -> MeshReport:
    """Extract a watertight STL surface from a binary 3D mask using marching cubes and Taubin smoothing.

    Padding by 1 voxel guarantees boundary closure; Taubin filtering smooths staircases without shrinkage.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    binary = mask > 0
    if not binary.any():
        raise ValueError("Cannot build mesh from an empty mask")

    padded = np.pad(binary, pad_width=1, mode="constant", constant_values=0).astype(np.float32)
    verts, faces, _, _ = measure.marching_cubes(
        padded,
        level=0.5,
        spacing=tuple(float(s) for s in spacing_mm),
    )

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if taubin_iterations > 0:
        trimesh.smoothing.filter_taubin(mesh, iterations=taubin_iterations)

    mesh.apply_translation(-mesh.centroid)
    if scale != 1.0:
        mesh.apply_scale(float(scale))
    mesh.fix_normals()
    mesh.fill_holes()
    if mesh.volume < 0:
        mesh.invert()
        mesh.fix_normals()

    expected_ml = volume_ml(binary, spacing_mm) * (scale**3)
    actual_ml = float(abs(mesh.volume) / 1000.0)
    err_pct = abs(actual_ml - expected_ml) / max(expected_ml, 1e-9) * 100.0

    saved_path: Path | None = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path))
        saved_path = out_path

    extents = tuple(float(x) for x in mesh.extents)
    return MeshReport(
        mesh=mesh,
        faces=len(mesh.faces),
        vertices=len(mesh.vertices),
        is_watertight=bool(mesh.is_watertight),
        mask_volume_ml=expected_ml,
        mesh_volume_ml=actual_ml,
        volume_error_pct=err_pct,
        extents_mm=(extents[0], extents[1], extents[2]),
        stl_path=saved_path,
    )
