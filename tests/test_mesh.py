"""Milestone M3 tests: watertight STL mesh generation, volume fidelity, and scale factor."""

from pathlib import Path

import numpy as np
import trimesh

from phantomforge.io import generate_synthetic_ct
from phantomforge.mesh import mask_to_mesh


def test_mask_to_watertight_stl_and_volume(tmp_path: Path) -> None:
    _, gt = generate_synthetic_ct(
        shape=(80, 80, 56), spacing_mm=(1.5, 1.5, 1.5), noise_std_hu=0.0
    )
    stl_full = tmp_path / "liver_100.stl"
    rep_full = mask_to_mesh(gt.data, gt.spacing_mm, out_path=stl_full, scale=1.0)

    assert rep_full.is_watertight is True
    assert rep_full.volume_error_pct < 3.0
    assert stl_full.exists()

    reloaded = trimesh.load_mesh(str(stl_full))
    assert reloaded.is_watertight is True

    stl_half = tmp_path / "liver_050.stl"
    rep_half = mask_to_mesh(gt.data, gt.spacing_mm, out_path=stl_half, scale=0.5)
    assert rep_half.is_watertight is True
    assert rep_half.volume_error_pct < 3.0
    assert np.isclose(rep_half.mesh_volume_ml, rep_full.mesh_volume_ml * 0.125, rtol=1e-2)
