"""Colab T4 GPU experiment: LiTS liver segmentation (Classical vs TotalSegmentator vs Fine-tuned U-Net).

Runs on Google Colab with Kaggle LiTS (`andrewmvd/liver-tumor-segmentation`, CC BY-NC-ND 4.0).
Enforces strict patient-wise splits and reports 3D Dice and HD95 (mean ± std across patients).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def ensure_packages() -> None:
    pkgs = ["segmentation-models-pytorch", "TotalSegmentator", "nibabel", "opencv-python-headless"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def ensure_kaggle_data(data_dir: Path) -> None:
    if any(data_dir.rglob("volume*.nii*")):
        print(f"Found existing LiTS volumes in {data_dir}")
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
            os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
        except Exception as exc:
            kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
            if not kaggle_json.exists():
                raise RuntimeError(
                    "Kaggle credentials missing. Set KAGGLE_USERNAME and KAGGLE_KEY in Colab Secrets or env."
                ) from exc

    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            "andrewmvd/liver-tumor-segmentation",
            "-p",
            str(data_dir),
            "--unzip",
        ],
        check=True,
    )


def index_pairs(data_dir: Path) -> list[tuple[int, Path, Path]]:
    def _scan(pat: str) -> dict[int, Path]:
        out: dict[int, Path] = {}
        for p in glob.glob(str(data_dir / "**" / pat), recursive=True):
            m = re.search(r"-(\d+)", Path(p).name)
            if m:
                out[int(m.group(1))] = Path(p)
        return out

    vols = _scan("volume*.nii*")
    segs = _scan("segmentation*.nii*")
    common = sorted(set(vols) & set(segs))
    return [(c, vols[c], segs[c]) for c in common]


def load_ct(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    img = nib.as_closest_canonical(nib.load(str(path)))
    return img.get_fdata(dtype=np.float32), tuple(float(z) for z in img.header.get_zooms()[:3])


def window(arr: np.ndarray, lo: float = -100.0, hi: float = 200.0) -> np.ndarray:
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def dice3d(a: np.ndarray, b: np.ndarray) -> float:
    a_b, b_b = a > 0, b > 0
    denom = int(a_b.sum()) + int(b_b.sum())
    return 1.0 if denom == 0 else float(2.0 * (a_b & b_b).sum() / denom)


def hd95_mm(a: np.ndarray, b: np.ndarray, sp: tuple[float, float, float]) -> float:
    a_b, b_b = a > 0, b > 0
    if not a_b.any() and not b_b.any():
        return 0.0
    if not a_b.any() or not b_b.any():
        return float("nan")
    sa = a_b ^ ndi.binary_erosion(a_b)
    sb = b_b ^ ndi.binary_erosion(b_b)
    da = ndi.distance_transform_edt(~b_b, sampling=sp)[sa if sa.any() else a_b]
    db = ndi.distance_transform_edt(~a_b, sampling=sp)[sb if sb.any() else b_b]
    return float(np.percentile(np.concatenate([da, db]), 95))


def classical_baseline(ct: np.ndarray) -> np.ndarray:
    sm = ndi.gaussian_filter(ct.astype(np.float32), sigma=1.0)
    m = (sm >= 35.0) & (sm <= 115.0)
    m = ndi.binary_closing(m, iterations=2)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    return m.astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data/lits"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/lits_results"))
    parser.add_argument("--n-cases", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-totalseg", action="store_true", default=True)
    args, _ = parser.parse_known_args()

    ensure_packages()
    ensure_kaggle_data(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import segmentation_models_pytorch as smp
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    pairs = index_pairs(args.data_dir)
    assert len(pairs) >= args.n_cases, f"Only found {len(pairs)} paired LiTS cases"
    rng = np.random.default_rng(args.seed)
    chosen_idx = rng.permutation(len(pairs))[: args.n_cases]
    chosen = [pairs[int(i)] for i in chosen_idx]
    pair_map = {cid: (vp, sp) for cid, vp, sp in chosen}

    n_val = max(2, len(chosen) // 5)
    val_ids = [cid for cid, _, _ in chosen[:n_val]]
    train_ids = [cid for cid, _, _ in chosen[n_val:]]
    print(f"Patient split: {len(train_ids)} train cases, {len(val_ids)} val cases")

    size = 256
    slice_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cid in train_ids + val_ids:
        vp, sp = pair_map[cid]
        ct, _ = load_ct(vp)
        lab, _ = load_ct(sp)
        lab_b = lab > 0.5
        pos = [z for z in range(ct.shape[2]) if lab_b[:, :, z].any()]
        neg = [z for z in range(ct.shape[2]) if not lab_b[:, :, z].any()]
        neg_keep = (
            list(rng.choice(neg, min(len(neg), max(1, len(pos) // 5)), replace=False)) if neg else []
        )
        zs = sorted(pos + neg_keep)
        x_s = np.stack(
            [cv2.resize(window(ct[:, :, z]), (size, size), interpolation=cv2.INTER_AREA) for z in zs]
        ).astype(np.float16)
        y_s = np.stack(
            [
                cv2.resize(
                    lab_b[:, :, z].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST
                )
                for z in zs
            ]
        )
        slice_cache[cid] = (x_s, y_s)
        del ct, lab, lab_b

    class SliceDS(Dataset):
        def __init__(self, ids: list[int], train: bool) -> None:
            self.x = np.concatenate([slice_cache[i][0] for i in ids])
            self.y = np.concatenate([slice_cache[i][1] for i in ids])
            self.train = train

        def __len__(self) -> int:
            return len(self.x)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.x[idx].astype(np.float32)
            y = self.y[idx].astype(np.float32)
            if self.train:
                if rng.random() < 0.5:
                    x, y = x[:, ::-1], y[:, ::-1]
                if rng.random() < 0.5:
                    x, y = x[::-1], y[::-1]
                x = np.clip(x * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0.0, 1.0)
            return torch.from_numpy(np.ascontiguousarray(x))[None], torch.from_numpy(
                np.ascontiguousarray(y)
            )[None]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    dl_tr = DataLoader(SliceDS(train_ids, True), batch_size=16, shuffle=True, num_workers=2, drop_last=True)
    dl_va = DataLoader(SliceDS(val_ids, False), batch_size=16, num_workers=2)

    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=1, classes=1).to(dev)
    bce, dice_l = nn.BCEWithLogitsLoss(), smp.losses.DiceLoss("binary")

    def fit(epochs: int, lr_enc: float, lr_dec: float, freeze_enc: bool, tag: str) -> None:
        for p in model.encoder.parameters():
            p.requires_grad = not freeze_enc
        groups = [
            {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr_enc},
            {"params": list(model.decoder.parameters()) + list(model.segmentation_head.parameters()), "lr": lr_dec},
        ]
        groups = [g for g in groups if g["params"]]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * len(dl_tr)
        )
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
        for ep in range(epochs):
            model.train()
            if freeze_enc:
                model.encoder.eval()
            tot_loss = 0.0
            for xb, yb in dl_tr:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
                    logits = model(xb)
                    loss = 0.5 * bce(logits, yb) + 0.5 * dice_l(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot_loss += float(loss.item())
            model.eval()
            inter = tot = 0.0
            with torch.no_grad():
                for xb, yb in dl_va:
                    pr = (torch.sigmoid(model(xb.to(dev))) > 0.5).float().cpu()
                    inter += float((pr * yb).sum())
                    tot += float(pr.sum() + yb.sum())
            print(f"[{tag}] ep {ep+1}/{epochs} loss={tot_loss/len(dl_tr):.4f} val_slice_dice={2*inter/max(tot,1):.4f}")

    fit(3, 0.0, 1e-3, True, "StageA_decoder")
    fit(12, 1e-4, 5e-4, False, "StageB_finetune")

    rows: list[dict[str, object]] = []
    vis_saved = False
    for cid in val_ids:
        vp, sp = pair_map[cid]
        ct, zoom = load_ct(vp)
        gt = load_ct(sp)[0] > 0.5

        # 1. Classical
        m_cls = classical_baseline(ct)
        rows.append({"case": cid, "method": "classical_hu", "dice3d": dice3d(m_cls, gt), "hd95_mm": hd95_mm(m_cls, gt, zoom)})

        # 2. Fine-tuned U-Net
        n0, n1, depth = ct.shape
        sl = np.stack([cv2.resize(window(ct[:, :, z]), (size, size), interpolation=cv2.INTER_AREA) for z in range(depth)]).astype(np.float32)
        probs = []
        model.eval()
        with torch.no_grad():
            for i in range(0, depth, 16):
                probs.append(torch.sigmoid(model(torch.from_numpy(sl[i : i + 16, None]).to(dev)))[:, 0].cpu().numpy())
        p3 = np.stack([cv2.resize(p, (n1, n0), interpolation=cv2.INTER_LINEAR) for p in np.concatenate(probs)], axis=-1)
        m_unet = p3 > 0.5
        lab_u, nu = ndi.label(m_unet)
        if nu > 1:
            m_unet = lab_u == (int(np.argmax(ndi.sum(m_unet, lab_u, range(1, nu + 1)))) + 1)
        rows.append({"case": cid, "method": "unet_resnet34_finetuned", "dice3d": dice3d(m_unet, gt), "hd95_mm": hd95_mm(m_unet, gt, zoom)})

        # 3. Pretrained TotalSegmentator (open 'total' task, liver ROI)
        if args.run_totalseg:
            ts_dir = args.out_dir / f"ts_{cid}"
            subprocess.run(
                ["TotalSegmentator", "-i", str(vp), "-o", str(ts_dir), "-ta", "total", "-rs", "liver", "--fast"],
                check=True,
            )
            ts_img = nib.as_closest_canonical(nib.load(str(ts_dir / "liver.nii.gz")))
            m_ts = ts_img.get_fdata() > 0.5
            rows.append({"case": cid, "method": "totalsegmentator_fast", "dice3d": dice3d(m_ts, gt), "hd95_mm": hd95_mm(m_ts, gt, zoom)})

        if not vis_saved:
            z = int(np.argmax(gt.sum(axis=(0, 1))))
            fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
            for axis, title, ov in zip(ax, ["LiTS CT", "Ground Truth", "Fine-tuned U-Net"], [None, gt, m_unet], strict=True):
                axis.imshow(np.rot90(window(ct[:, :, z])), cmap="gray")
                if ov is not None:
                    axis.imshow(np.rot90(ov[:, :, z]), alpha=0.45, cmap="cool")
                axis.set_title(title)
                axis.axis("off")
            fig.suptitle(f"LiTS Held-out Validation Case {cid} (REAL CT)")
            fig.tight_layout()
            fig.savefig(args.out_dir / "lits_seg_comparison.png", dpi=160)
            plt.close(fig)
            vis_saved = True

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "lits_val_cases.csv", index=False)
    summary = df.groupby("method")[["dice3d", "hd95_mm"]].agg(["mean", "std"]).round(4)
    summary.to_csv(args.out_dir / "lits_summary.csv")
    meta = {"n_cases": args.n_cases, "n_train": len(train_ids), "n_val": len(val_ids), "val_ids": val_ids, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (args.out_dir / "lits_meta.json").write_text(json.dumps(meta, indent=2))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
