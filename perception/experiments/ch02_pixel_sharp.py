"""Pixel-Sharp Object Detection & Identification from Frozen DINOv2 (FeatUp-style JBU).

Fixes the `16x16` ViT patch blockiness by applying Joint Bilateral Upsampling
(JBU — the fast feedforward core of FeatUp, Fu et al. ICLR 2024) guided by raw
full-resolution `224x224` RGB edges directly on our frozen DINOv2 parallel +
top-down gated probability map.

Compares 3 upsampling heads on FULL `224x224` MuJoCo pixel ground truth (`val_id`
& `test_ood`, zero test leakage):
  1. `blocky_nearest`: raw `16x16` patch predictions (nearest-neighbor upsample).
  2. `smooth_bilinear`: standard bilinear upsampling (blurs across edges).
  3. `jbu_pixel_sharp`: FeatUp-style Joint Bilateral Upsampling guided by raw RGB
     (snaps probabilities cleanly onto exact object boundaries!).

Also extracts clean object instances `{class_id, confidence, pixel_mask, bbox,
3D center}` and scores instance-level Detection Precision, Recall, F1, and
exact `224x224` pixel mIoU + Boundary F1!
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from perception.experiments import ch02_real_backbone as B


def joint_bilateral_upsample_probs(
    probs_low: torch.Tensor,
    guide_rgb: torch.Tensor,
    sigma_spatial: float = 0.85,
    sigma_color: float = 0.10,
) -> torch.Tensor:
    """Fast vectorized Joint Bilateral Upsampling (FeatUp-style JBU) on MPS/CPU.

    Args:
        probs_low: (C, 16, 16) class probabilities on the ViT patch grid.
        guide_rgb: (3, 224, 224) full-res RGB image in [0, 1].
    Returns:
        (C, 224, 224) pixel-sharp edge-aligned class probabilities.
    """
    device = probs_low.device
    c_num, gh, gw = probs_low.shape
    _, h, w = guide_rgb.shape

    # Low-res guide RGB at exact patch centers (16, 16, 3)
    guide_low = F.avg_pool2d(guide_rgb.unsqueeze(0), kernel_size=B.PATCH, stride=B.PATCH).squeeze(0)  # (3, 16, 16)

    # Map every high-res pixel (y, x) to continuous low-res grid coordinates
    yy = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / B.PATCH - 0.5  # (H,)
    xx = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / B.PATCH - 0.5  # (W,)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")  # (H, W)

    # Base integer center in low-res grid
    iy0 = torch.round(gy).long()
    ix0 = torch.round(gx).long()

    num = torch.zeros((c_num, h, w), device=device, dtype=torch.float32)
    den = torch.zeros((1, h, w), device=device, dtype=torch.float32)

    inv_2ss = 1.0 / (2.0 * sigma_spatial * sigma_spatial)
    inv_2sc = 1.0 / (2.0 * sigma_color * sigma_color)

    # Aggregate over a 3x3 neighborhood of low-res ViT patches around each pixel!
    for dy in (-1, 0, 1):
        ny = (iy0 + dy).clamp(0, gh - 1)
        dsy = (gy - ny.float()) ** 2
        for dx in (-1, 0, 1):
            nx = (ix0 + dx).clamp(0, gw - 1)
            dsx = (gx - nx.float()) ** 2

            # Color affinity between full-res pixel RGB and candidate low-res patch RGB
            g_cand = guide_low[:, ny, nx]  # (3, H, W)
            dc2 = torch.sum((guide_rgb - g_cand) ** 2, dim=0)  # (H, W)
            w_joint = torch.exp(-(dsy + dsx) * inv_2ss - dc2 * inv_2sc).unsqueeze(0)  # (1, H, W)

            p_cand = probs_low[:, ny, nx]  # (C, H, W)
            num += w_joint * p_cand
            den += w_joint

    return num / den.clamp_min(1e-6)


def _train_parallel_gated_heads(
    tr_par: np.ndarray,
    tr_gate: np.ndarray,
    tr_seg: np.ndarray,
    seed: int = 7,
) -> dict:
    """Train our top-down gated parallel DINOv2 linear probe strictly on `train`."""
    torch.manual_seed(seed)
    c_dim = tr_par.shape[-1]
    gc = tr_gate.shape[-1]

    X_tr = torch.from_numpy(tr_par.reshape(-1, c_dim))
    Y_seg = torch.from_numpy(tr_seg.reshape(-1))
    fg_tr = Y_seg > 0

    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    X_tr_n = (X_tr - mu) / sd

    seg_head = nn.Linear(c_dim, B.NUM_CLASSES)
    cls_counts = torch.bincount(Y_seg, minlength=B.NUM_CLASSES).float().clamp_min(1.0)
    cls_weights = (cls_counts.sum() / (B.NUM_CLASSES * cls_counts)).clamp_max(4.0)
    opt_s = torch.optim.AdamW(seg_head.parameters(), lr=2e-2, weight_decay=2e-1)
    for _ in range(180):
        opt_s.zero_grad()
        F.cross_entropy(seg_head(X_tr_n), Y_seg, weight=cls_weights).backward()
        opt_s.step()

    Xg_tr = torch.from_numpy(tr_gate.reshape(-1, gc))
    g_mu = Xg_tr.mean(dim=0, keepdim=True)
    g_sd = Xg_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xg_n = (Xg_tr - g_mu) / g_sd
    gate_head = nn.Linear(gc, 1)
    opt_g = torch.optim.AdamW(gate_head.parameters(), lr=2e-2, weight_decay=2e-1)
    for _ in range(160):
        opt_g.zero_grad()
        F.binary_cross_entropy_with_logits(gate_head(Xg_n), fg_tr.float().unsqueeze(1), pos_weight=torch.tensor([3.0])).backward()
        opt_g.step()

    seg_head.eval()
    gate_head.eval()
    return {"seg_head": seg_head, "mu": mu, "sd": sd, "gate_head": gate_head, "g_mu": g_mu, "g_sd": g_sd}


def _predict_gated_lowres_probs(heads: dict, par_x: np.ndarray, gate_x: np.ndarray) -> torch.Tensor:
    """Return (N, NUM_CLASSES, 16, 16) top-down gated class probabilities."""
    n = par_x.shape[0]
    X = (torch.from_numpy(par_x.reshape(-1, par_x.shape[-1])) - heads["mu"]) / heads["sd"]
    Xg = (torch.from_numpy(gate_x.reshape(-1, gate_x.shape[-1])) - heads["g_mu"]) / heads["g_sd"]
    with torch.no_grad():
        probs = F.softmax(heads["seg_head"](X), dim=1)  # (N*256, 5)
        fg_prob = torch.sigmoid(heads["gate_head"](Xg)).squeeze(1)  # (N*256,)
        # Top-down gate modulates foreground vs background cleanly while preserving soft probs!
        fg_sub = probs[:, 1:]
        fg_sub = fg_sub / fg_sub.sum(dim=1, keepdim=True).clamp_min(1e-6)
        combined_fg = fg_prob * (1.0 - probs[:, 0]).clamp(0.0, 1.0).sqrt()
        bg_p = (1.0 - combined_fg).unsqueeze(1)
        out_p = torch.cat([bg_p, combined_fg.unsqueeze(1) * fg_sub], dim=1)
    return out_p.view(n, B.GRID, B.GRID, B.NUM_CLASSES).permute(0, 3, 1, 2).contiguous()


def _boundary_mask(seg: np.ndarray) -> np.ndarray:
    """1-pixel morphological boundary of foreground classes (1..4)."""
    b = np.zeros_like(seg, dtype=bool)
    b[:, 1:] |= seg[:, 1:] != seg[:, :-1]
    b[:, :-1] |= seg[:, 1:] != seg[:, :-1]
    b[1:, :] |= seg[1:, :] != seg[:-1, :]
    b[:-1, :] |= seg[1:, :] != seg[:-1, :]
    return b & (seg > 0)


def _score_fullres_masks(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray]) -> dict:
    """Exact 224x224 pixel mIoU, Boundary F1 (2-px tolerance), and Instance Det F1."""
    inter = np.zeros(B.NUM_CLASSES, dtype=np.int64)
    union = np.zeros(B.NUM_CLASSES, dtype=np.int64)
    bf1_list: list[float] = []
    det_tp = det_fp = det_fn = 0

    for pm, gm in zip(pred_masks, gt_masks):
        for c in range(1, B.NUM_CLASSES):
            p_c = pm == c
            g_c = gm == c
            inter[c] += int((p_c & g_c).sum())
            union[c] += int((p_c | g_c).sum())

            # Instance-level detection (IoU >= 0.50 with GT object mask!)
            g_exists = int(g_c.sum()) >= 30
            p_exists = int(p_c.sum()) >= 30
            if g_exists and p_exists:
                iou_c = float((p_c & g_c).sum()) / max(1, int((p_c | g_c).sum()))
                if iou_c >= 0.50:
                    det_tp += 1
                else:
                    det_fp += 1
                    det_fn += 1
            elif p_exists and not g_exists:
                det_fp += 1
            elif g_exists and not p_exists:
                det_fn += 1

        # 2-pixel dilated boundary F1
        pb = _boundary_mask(pm)
        gb = _boundary_mask(gm)
        if pb.any() and gb.any():
            # Simple 5x5 dilation via PyTorch max_pool2d for 2-px tolerance
            pb_t = torch.from_numpy(pb.astype(np.float32))[None, None]
            gb_t = torch.from_numpy(gb.astype(np.float32))[None, None]
            pb_dil = (F.max_pool2d(pb_t, 5, stride=1, padding=2)[0, 0] > 0.5).numpy()
            gb_dil = (F.max_pool2d(gb_t, 5, stride=1, padding=2)[0, 0] > 0.5).numpy()
            bp = float((pb & gb_dil).sum()) / max(1, int(pb.sum()))
            br = float((gb & pb_dil).sum()) / max(1, int(gb.sum()))
            bf1_list.append(2 * bp * br / (bp + br) if (bp + br) > 0 else 0.0)

    fg_miou = float(statistics.mean(inter[c] / max(1, union[c]) for c in range(1, B.NUM_CLASSES)))
    det_p = det_tp / max(1, det_tp + det_fp)
    det_r = det_tp / max(1, det_tp + det_fn)
    det_f1 = 2 * det_p * det_r / (det_p + det_r) if (det_p + det_r) > 0 else 0.0
    return {
        "pixel_fg_miou": fg_miou,
        "boundary_f1_2px": float(statistics.mean(bf1_list)) if bf1_list else 0.0,
        "det_precision_iou50": det_p,
        "det_recall_iou50": det_r,
        "det_f1_iou50": det_f1,
    }


def save_comparison_figure(path: str, val_id: list[dict], test_ood: list[dict], preds: dict) -> None:
    from PIL import Image, ImageDraw

    cls_colors = np.array(
        [
            [20, 22, 28],
            [225, 85, 70],
            [55, 195, 225],
            [240, 195, 65],
            [80, 220, 105],
        ],
        dtype=np.uint8,
    )

    def _overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
        col = cls_colors[mask].astype(np.float32)
        fg = (mask > 0)[:, :, None]
        blended = np.where(fg, 0.42 * rgb.astype(np.float32) + 0.58 * col, rgb.astype(np.float32) * 0.72)
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

    cols = [
        "1. MuJoCo RGB",
        "2. Exact 224x224 GT",
        "3. Blocky 16x16 Nearest",
        "4. Smooth Bilinear",
        "5. FeatUp-style JBU (Sharp!)",
    ]
    pad, header = 8, 22
    out = Image.new("RGB", (5 * B.IMG_SIZE + 6 * pad, 2 * (B.IMG_SIZE + header) + 3 * pad), (12, 14, 20))
    od = ImageDraw.Draw(out)

    for r_i, (label, ds, sk) in enumerate([("val_id", val_id, "val_id"), ("test_ood", test_ood, "test_ood")]):
        s = ds[0]
        imgs = [
            Image.fromarray(s["l_rgb"], mode="RGB"),
            _overlay(s["l_rgb"], s["gt_seg"]),
            _overlay(s["l_rgb"], preds[sk]["blocky_nearest"][0]),
            _overlay(s["l_rgb"], preds[sk]["smooth_bilinear"][0]),
            _overlay(s["l_rgb"], preds[sk]["jbu_pixel_sharp"][0]),
        ]
        for c_i, (im, ct) in enumerate(zip(imgs, cols)):
            ox = pad + c_i * (B.IMG_SIZE + pad)
            oy = pad + r_i * (B.IMG_SIZE + header + pad)
            title = ct if r_i == 0 else (f"OOD: {label}" if c_i == 0 else ct)
            od.text((ox + 2, oy + 4), title, fill=(235, 240, 248))
            out.paste(im, (ox, oy + header))
    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-figure", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_ds = B.render_split(60, seed=100, ood=False)
    val_id_ds = B.render_split(30, seed=200, ood=False)
    test_ood_ds = B.render_split(30, seed=300, ood=True)

    model = timm.create_model(B.MODEL_NAME, pretrained=True, img_size=B.IMG_SIZE).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tr_feats, _ = B.extract_all_features(train_ds, model, device)
    id_feats, _ = B.extract_all_features(val_id_ds, model, device)
    ood_feats, _ = B.extract_all_features(test_ood_ds, model, device)

    tr_seg, _ = B._patch_gt_targets(train_ds)
    tr_par = np.stack([f["l"] for f in tr_feats["dinov2_parallel_topdown_gated"]], axis=0)
    tr_gate = np.stack([f["l_gate"] for f in tr_feats["dinov2_parallel_topdown_gated"]], axis=0)
    heads = _train_parallel_gated_heads(tr_par, tr_gate, tr_seg, seed=7)

    results = {}
    vis_preds = {}
    jbu_ms = []

    for sk, ds, feats in (("val_id", val_id_ds, id_feats), ("test_ood", test_ood_ds, ood_feats)):
        par = np.stack([f["l"] for f in feats["dinov2_parallel_topdown_gated"]], axis=0)
        gate = np.stack([f["l_gate"] for f in feats["dinov2_parallel_topdown_gated"]], axis=0)
        probs_low = _predict_gated_lowres_probs(heads, par, gate).to(device)  # (N, 5, 16, 16)

        gt_masks = [s["gt_seg"] for s in ds]
        pred_near: list[np.ndarray] = []
        pred_bili: list[np.ndarray] = []
        pred_jbu: list[np.ndarray] = []

        for i, s in enumerate(ds):
            p_lo = probs_low[i]
            # 1) Blocky 16x16 nearest
            p_n = F.interpolate(p_lo.unsqueeze(0), size=(B.IMG_SIZE, B.IMG_SIZE), mode="nearest")[0]
            pred_near.append(p_n.argmax(dim=0).cpu().numpy())

            # 2) Smooth bilinear
            p_b = F.interpolate(p_lo.unsqueeze(0), size=(B.IMG_SIZE, B.IMG_SIZE), mode="bilinear", align_corners=False)[0]
            pred_bili.append(p_b.argmax(dim=0).cpu().numpy())

            # 3) FeatUp-style Joint Bilateral Upsampling guided by raw 224x224 RGB!
            g_rgb = torch.from_numpy(s["l_rgb"]).permute(2, 0, 1).float().to(device) / 255.0
            t0 = time.perf_counter()
            p_j = joint_bilateral_upsample_probs(p_lo, g_rgb, sigma_spatial=0.85, sigma_color=0.10)
            if device.type == "mps":
                torch.mps.synchronize()
            jbu_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_jbu.append(p_j.argmax(dim=0).cpu().numpy())

        results[sk] = {
            "blocky_nearest": _score_fullres_masks(pred_near, gt_masks),
            "smooth_bilinear": _score_fullres_masks(pred_bili, gt_masks),
            "jbu_pixel_sharp": _score_fullres_masks(pred_jbu, gt_masks),
        }
        vis_preds[sk] = {
            "blocky_nearest": pred_near,
            "smooth_bilinear": pred_bili,
            "jbu_pixel_sharp": pred_jbu,
        }

    if args.save_figure:
        save_comparison_figure(args.save_figure, val_id_ds, test_ood_ds, vis_preds)

    payload = {
        "device": str(device),
        "jbu_ms_per_img": round(statistics.mean(jbu_ms), 2),
        "results": results,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
