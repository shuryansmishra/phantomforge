"""Patient-wise U-Net training and inference utilities (Colab GPU with PyTorch/SMP/MONAI)."""

from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np


def split_patients(
    case_ids: list[int],
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split case IDs strictly at the patient level so adjacent 2D slices never leak across splits."""
    if len(case_ids) < 2:
        raise ValueError(f"Need at least 2 patient cases to split, got {len(case_ids)}")
    rng = np.random.default_rng(seed)
    perm = [int(c) for c in rng.permutation(sorted(set(case_ids)))]
    n_val = max(1, round(len(perm) * val_fraction))
    n_val = min(n_val, len(perm) - 1)
    return perm[n_val:], perm[:n_val]


def index_lits_pairs(data_dir: Path) -> list[tuple[int, Path, Path]]:
    """Discover and pair LiTS ``volume-*.nii*`` and ``segmentation-*.nii*`` files by case ID."""
    def _scan(pattern: str) -> dict[int, Path]:
        out: dict[int, Path] = {}
        for p in glob.glob(str(data_dir / "**" / pattern), recursive=True):
            m = re.search(r"-(\d+)", Path(p).name)
            if m:
                out[int(m.group(1))] = Path(p)
        return out

    vols = _scan("volume*.nii*")
    segs = _scan("segmentation*.nii*")
    common = sorted(set(vols) & set(segs))
    return [(cid, vols[cid], segs[cid]) for cid in common]


def _require_deep_deps() -> tuple[object, object]:
    try:
        import segmentation_models_pytorch as smp  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch and segmentation-models-pytorch are required for U-Net training/inference. "
            "Run on Google Colab T4 GPU (`pip install segmentation-models-pytorch`)."
        ) from exc
    return torch, smp


def predict_volume_unet(
    ct_data: np.ndarray,
    checkpoint_path: Path,
    *,
    hu_low: float = -100.0,
    hu_high: float = 200.0,
    slice_size: int = 256,
    threshold: float = 0.5,
) -> np.ndarray:
    """Run slice-wise 2D ResNet-34 U-Net inference and stack predictions back to 3D."""
    import cv2
    from scipy import ndimage as ndi

    torch, smp = _require_deep_deps()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=1, classes=1).to(dev)
    state = torch.load(str(checkpoint_path), map_location=dev)
    model.load_state_dict(state)
    model.eval()

    n0, n1, depth = ct_data.shape
    win = np.clip((ct_data.astype(np.float32) - hu_low) / (hu_high - hu_low), 0.0, 1.0)
    slices = np.stack(
        [cv2.resize(win[:, :, z], (slice_size, slice_size), interpolation=cv2.INTER_AREA) for z in range(depth)]
    ).astype(np.float32)

    preds = []
    with torch.no_grad():
        for i in range(0, depth, 16):
            batch = torch.from_numpy(slices[i : i + 16, None]).to(dev)
            probs = torch.sigmoid(model(batch))[:, 0].cpu().numpy()
            preds.append(probs)
    prob_3d = np.concatenate(preds, axis=0)
    prob_orig = np.stack(
        [cv2.resize(p, (n1, n0), interpolation=cv2.INTER_LINEAR) for p in prob_3d], axis=-1
    )
    mask = prob_orig > threshold
    labels, n_comp = ndi.label(mask)
    if n_comp > 1:
        sizes = ndi.sum(mask, labels, range(1, n_comp + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    return mask.astype(np.uint8)
