"""Tests for M7 segmentation wrappers (patient splits, graceful fallback) and M9 imaging."""

from pathlib import Path

import numpy as np
import pytest

from phantomforge.imaging.ultrasound import run_kwave_simulation, simulate_bmode_phantom
from phantomforge.imaging.xray import render_xray_projection
from phantomforge.segment.totalseg import is_totalseg_available, segment_totalseg
from phantomforge.segment.unet import index_lits_pairs, split_patients


def test_patient_wise_split_disjoint() -> None:
    cases = list(range(30))
    train_ids, val_ids = split_patients(cases, val_fraction=0.2, seed=42)
    assert len(train_ids) == 24
    assert len(val_ids) == 6
    assert set(train_ids).isdisjoint(set(val_ids))


def test_index_lits_pairs(tmp_path: Path) -> None:
    (tmp_path / "volume-0.nii.gz").write_bytes(b"")
    (tmp_path / "segmentation-0.nii.gz").write_bytes(b"")
    (tmp_path / "volume-3.nii").write_bytes(b"")
    pairs = index_lits_pairs(tmp_path)
    assert len(pairs) == 1 and pairs[0][0] == 0


def test_totalseg_graceful_fallback(tmp_path: Path) -> None:
    if not is_totalseg_available():
        with pytest.raises(ImportError, match="TotalSegmentator"):
            segment_totalseg(tmp_path / "ct.nii.gz", tmp_path / "out")


def test_ultrasound_sos_depth_shift_and_optional_wrappers(tmp_path: Path) -> None:
    res_tissue = simulate_bmode_phantom(speed_of_sound_m_s=1540.0, seed=42)
    res_silicone = simulate_bmode_phantom(
        speed_of_sound_m_s=1000.0, seed=42, out_plot=tmp_path / "us_silicone.png"
    )
    assert res_silicone.synthetic is True
    assert np.isclose(res_tissue.displayed_lesion_depth_cm, 4.5, atol=0.05)
    assert res_silicone.displayed_lesion_depth_cm > 6.5
    assert (tmp_path / "us_silicone.png").exists()

    with pytest.raises(ImportError, match="k-wave-python"):
        run_kwave_simulation()
    with pytest.raises(ImportError, match="gVXR"):
        render_xray_projection(tmp_path / "liver.stl", tmp_path / "xray.png")
