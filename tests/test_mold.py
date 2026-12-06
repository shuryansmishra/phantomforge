"""Milestone M4 tests: two-part parametric mold generation and cavity volume fidelity."""

from pathlib import Path

from phantomforge.io import generate_synthetic_ct
from phantomforge.mesh import mask_to_mesh
from phantomforge.mold import generate_two_part_mold


def test_two_part_mold_cavity_and_features(tmp_path: Path) -> None:
    _, gt = generate_synthetic_ct(
        shape=(64, 64, 48), spacing_mm=(1.5, 1.5, 1.5), noise_std_hu=0.0
    )
    organ_stl = tmp_path / "organ.stl"
    mask_to_mesh(gt.data, gt.spacing_mm, out_path=organ_stl, scale=0.7)

    mold_dir = tmp_path / "molds"
    report = generate_two_part_mold(organ_stl, mold_dir, wall_margin_mm=12.0)

    assert report.mold_top_stl.exists()
    assert report.mold_bottom_stl.exists()
    assert report.cavity_error_pct < 3.0
    assert report.top_watertight is True
    assert report.bottom_watertight is True
    assert report.n_pins == 4
    assert report.n_vents == 2
    assert report.sprue_radius_mm > 0
