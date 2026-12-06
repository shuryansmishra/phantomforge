"""TotalSegmentator wrapper (Apache-2.0 default 'total' task; fails gracefully if absent)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from phantomforge.io import CTVolume, load_nifti


def is_totalseg_available() -> bool:
    """Return True if the TotalSegmentator CLI is installed on PATH."""
    return shutil.which("TotalSegmentator") is not None


def segment_totalseg(
    ct_path: Path,
    out_dir: Path,
    *,
    roi_subset: str = "liver",
    fast: bool = False,
) -> CTVolume:
    """Run TotalSegmentator (`total` task, Apache-2.0) on a CT NIfTI volume and load liver mask.

    Restricts to the open ``total`` task so no licensed TotalSegmentator sub-task weights are needed.
    """
    if not is_totalseg_available():
        raise ImportError(
            "TotalSegmentator is not installed locally. Install on Colab GPU via "
            "`pip install TotalSegmentator` (Apache-2.0 for the default 'total' task)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["TotalSegmentator", "-i", str(ct_path), "-o", str(out_dir), "-ta", "total", "-rs", roi_subset]
    if fast:
        cmd.append("--fast")
    subprocess.run(cmd, check=True)

    mask_path = out_dir / f"{roi_subset}.nii.gz"
    if not mask_path.exists():
        raise FileNotFoundError(f"Expected TotalSegmentator output at {mask_path}")
    mask_vol = load_nifti(mask_path, synthetic=False)
    return CTVolume(
        data=(mask_vol.data > 0.5).astype("uint8"),
        spacing_mm=mask_vol.spacing_mm,
        affine=mask_vol.affine,
        synthetic=False,
    )
