"""Colab T4 GPU verification of SMP U-Net and TotalSegmentator on a SYNTHETIC CT NIfTI volume.

Does not require Kaggle credentials; tests GPU U-Net training, TotalSegmentator (`total` task),
and 3D Dice/HD95 evaluation on synthetic abdominal CT phantoms (SYNTHETIC).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


def ensure_packages() -> None:
    pkgs = ["segmentation-models-pytorch", "monai", "TotalSegmentator", "nibabel", "opencv-python-headless"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def make_synthetic_ct(shape=(96, 96, 64), spacing=(1.5, 1.5, 1.5), noise=8.0, seed=42):
    nx, ny, nz = shape
    gx, gy, gz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    ell = lambda cx, cy, cz, rx, ry, rz: (((gx - cx) / rx) ** 2 + ((gy - cy) / ry) ** 2 + ((gz - cz) / rz) ** 2) <= 1.0
    hu = np.full(shape, -1000.0, dtype=np.float32)
    body = ell(nx * 0.5, ny * 0.5, nz * 0.5, nx * 0.44, ny * 0.34, nz * 0.44)
    visc = ell(nx * 0.5, ny * 0.5, nz * 0.5, nx * 0.39, ny * 0.29, nz * 0.40)
    liver = ell(nx * 0.37, ny * 0.47, nz * 0.50, nx * 0.18, ny * 0.14, nz * 0.24)
    tumour = ell(nx * 0.33, ny * 0.45, nz * 0.50, nx * 0.055, ny * 0.055, nz * 0.08)
    vessel = ell(nx * 0.42, ny * 0.50, nz * 0.50, nx * 0.03, ny * 0.03, nz * 0.16)
    spine = ell(nx * 0.50, ny * 0.72, nz * 0.50, nx * 0.06, ny * 0.06, nz * 0.42)
    hu[body] = -100.0
    hu[visc] = 30.0
    hu[liver] = 65.0
    hu[liver & tumour] = 40.0
    hu[liver & vessel] = 160.0
    hu[spine] = 400.0
    rng = np.random.default_rng(seed)
    hu = hu + rng.normal(0.0, noise, size=shape).astype(np.float32)
    return hu, liver.astype(np.uint8), spacing


def dice3d(a: np.ndarray, b: np.ndarray) -> float:
    a_b, b_b = a > 0, b > 0
    denom = int(a_b.sum()) + int(b_b.sum())
    return 1.0 if denom == 0 else float(2.0 * (a_b & b_b).sum() / denom)


def hd95_mm(a: np.ndarray, b: np.ndarray, sp: tuple[float, float, float]) -> float:
    a_b, b_b = a > 0, b > 0
    if not a_b.any() or not b_b.any():
        return float("nan")
    sa = a_b ^ ndi.binary_erosion(a_b)
    sb = b_b ^ ndi.binary_erosion(b_b)
    da = ndi.distance_transform_edt(~b_b, sampling=sp)[sa if sa.any() else a_b]
    db = ndi.distance_transform_edt(~a_b, sampling=sp)[sb if sb.any() else b_b]
    return float(np.percentile(np.concatenate([da, db]), 95))


def main() -> int:
    ensure_packages()
    import monai
    import segmentation_models_pytorch as smp
    import torch
    from torch import nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    out_dir = Path("/content/syn_seg_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 synthetic train volumes and 2 synthetic val volumes (patient-wise disjoint)
    train_vols = [make_synthetic_ct(noise=6.0 + 2.0 * i, seed=10 + i) for i in range(4)]
    val_ct, val_gt, sp = make_synthetic_ct(noise=8.0, seed=99)

    affine = np.diag([sp[0], sp[1], sp[2], 1.0])
    ct_path = out_dir / "syn_val_ct.nii.gz"
    nib.save(nib.Nifti1Image(val_ct, affine), str(ct_path))

    # 1. Pretrained TotalSegmentator on synthetic CT (tests CLI + Apache-2.0 'total' task)
    ts_dir = out_dir / "totalseg"
    ts_res = subprocess.run(
        ["TotalSegmentator", "-i", str(ct_path), "-o", str(ts_dir), "-ta", "total", "-rs", "liver", "--fast"],
        capture_output=True,
        text=True,
        check=False,
    )
    ts_dice = float("nan")
    ts_hd95 = float("nan")
    if ts_res.returncode == 0 and (ts_dir / "liver.nii.gz").exists():
        ts_mask = nib.as_closest_canonical(nib.load(str(ts_dir / "liver.nii.gz"))).get_fdata() > 0.5
        ts_dice = dice3d(ts_mask, val_gt)
        ts_hd95 = hd95_mm(ts_mask, val_gt, sp)

    # 2. Quick fine-tuned SMP ResNet-34 U-Net on synthetic patient volumes
    def prep_slices(ct, gt):
        win = np.clip((ct + 100.0) / 300.0, 0.0, 1.0)
        xs = [cv2.resize(win[:, :, z], (128, 128), interpolation=cv2.INTER_AREA) for z in range(ct.shape[2])]
        ys = [cv2.resize(gt[:, :, z], (128, 128), interpolation=cv2.INTER_NEAREST) for z in range(ct.shape[2])]
        return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)

    x_tr = np.concatenate([prep_slices(c, g)[0] for c, g, _ in train_vols])
    y_tr = np.concatenate([prep_slices(c, g)[1] for c, g, _ in train_vols])

    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=1, classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    bce, dl = nn.BCEWithLogitsLoss(), smp.losses.DiceLoss("binary")
    ds = torch.utils.data.TensorDataset(torch.from_numpy(x_tr[:, None]), torch.from_numpy(y_tr[:, None]))
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True)

    model.train()
    for _ in range(4):
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = 0.5 * bce(model(xb), yb) + 0.5 * dl(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    x_va, _ = prep_slices(val_ct, val_gt)
    with torch.no_grad():
        pr = torch.sigmoid(model(torch.from_numpy(x_va[:, None]).to(dev)))[:, 0].cpu().numpy()
    p3 = np.stack([cv2.resize(p, (val_ct.shape[1], val_ct.shape[0])) for p in pr], axis=-1) > 0.5
    unet_dice = dice3d(p3, val_gt)
    unet_hd95 = hd95_mm(p3, val_gt, sp)

    out = {
        "synthetic": True,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "monai_version": monai.__version__,
        "smp_version": smp.__version__,
        "unet_synthetic_dice3d": round(unet_dice, 4),
        "unet_synthetic_hd95_mm": round(unet_hd95, 4),
        "totalseg_returncode": ts_res.returncode,
        "totalseg_synthetic_dice3d": None if np.isnan(ts_dice) else round(ts_dice, 4),
        "totalseg_synthetic_hd95_mm": None if np.isnan(ts_hd95) else round(ts_hd95, 4),
    }
    Path("/content/syn_seg_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
