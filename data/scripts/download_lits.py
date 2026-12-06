"""Helper script to download the Kaggle LiTS dataset onto Colab or local gitignored storage."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def download_lits(out_dir: Path, slug: str = "andrewmvd/liver-tumor-segmentation") -> None:
    """Download and unzip LiTS via Kaggle CLI without embedding any credentials."""
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "kaggle CLI not found. Install via `uv tool install --with six kaggle` or `pip install kaggle`."
        )
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
    if not (has_env or has_file):
        raise RuntimeError(
            "Missing Kaggle credentials. Set KAGGLE_USERNAME/KAGGLE_KEY env vars or ~/.kaggle/kaggle.json."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", str(out_dir), "--unzip"]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/lits"),
        help="Destination directory (gitignored; use /content/data/lits on Colab).",
    )
    args = parser.parse_args()
    download_lits(args.out)
    print(f"Downloaded LiTS to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
