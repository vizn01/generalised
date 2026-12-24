"""Chapter 2 Real-Lab Experiment (P02): Frozen DINOv2 Parallel Multi-Layer vs Serial Readout.

Tests our neuroscience-inspired parallel multi-layer readout hypothesis on a REAL
pretrained vision foundation model (`vit_small_patch14_reg4_dinov2.lvd142m`,
frozen, with 4 register tokens) in a REAL 3D physics & rendering engine (MuJoCo
4.2.0) with textured 3D objects, shadows, occlusions, and an Out-of-Distribution
(OOD) generalization split (unseen lighting tint/direction + unseen camera pose).

Controlled comparison (5 probe seeds for mean ± std, identical rendered stereo RGB):
  1. `classical_rgb`: local RGB + gradient patch features (no foundation model).
  2. `dinov2_early_b3`: frozen DINOv2 Block 3 only (early local geometry/edges).
  3. `dinov2_last_b11`: frozen DINOv2 Block 11 only (standard serial last-layer readout).
  4. `dinov2_parallel_b3_7_11`: frozen DINOv2 Blocks [3, 7, 11] read in PARALLEL
     and fused into one unified semantic-spatial representation.

Evaluates THREE real robotics perception tasks from the SAME shared frozen features:
  A. Semantic Segmentation (foreground mIoU % on `val_id` & `test_ood`).
  B. Monocular Metric Depth Probe (median & MAE depth error in cm on `val_id` & `test_ood`).
  C. Zero-Shot Cross-View Stereo 3D Localization (epipolar feature matching between
     left & right MuJoCo cameras — zero stereo training! — median 3D error in cm).

Zero ground-truth leakage at test time: inference receives only MuJoCo rendered
uint8 RGB stereo pairs and camera calibration. MuJoCo ground-truth segmentation
and depth buffers are used strictly for training linear probes on `train` and
scoring on `val_id` / `test_ood`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time

import mujoco
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 224  # Exact native DINOv2 ViT-S/14 resolution (16x16 patch grid)
PATCH = 14
GRID = IMG_SIZE // PATCH  # 16
BASELINE_M = 0.12
FOVY_DEG = 50.0
FOCAL_PX = (IMG_SIZE / 2.0) / math.tan(math.radians(FOVY_DEG / 2.0))

MODEL_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
VARIANTS = (
    "classical_rgb",
    "dinov2_early_b3",
    "dinov2_last_b11",
    "dinov2_last_b11_gated",
    "dinov2_parallel_naive",
    "dinov2_parallel_topdown_gated",
)
# Classes: 0=background, 1=box, 2=cylinder, 3=sphere, 4=capsule
NUM_CLASSES = 5
CLASS_NAMES = ("bg", "box", "cylinder", "sphere", "capsule")


# ---------------------------------------------------------------------------
# MuJoCo 3D Textured Scene Generator (ID vs OOD lighting & viewpoint!)
# ---------------------------------------------------------------------------

def _make_mujoco_xml(ood: bool = False) -> str:
    if not ood:
        # Standard studio lighting, 24 deg elevation, neutral table
        light_pos = "0.2 -0.9 1.6"
        light_dir = "-0.1 0.4 -1.0"
        light_diff = "0.85 0.85 0.85"
        head_amb = "0.35 0.35 0.35"
        cam_y = -0.82
        cam_z = 0.44
        xyaxes = "1 0 0 0 0.34 0.94"  # gentle downward look (~20 deg)
        t_rgb1, t_rgb2 = "0.18 0.20 0.24", "0.24 0.26 0.31"
    else:
        # OOD: warm dimmed side lighting + steeper elevated camera angle (~35 deg) + darker table!
        light_pos = "-1.1 -0.2 1.1"
        light_dir = "0.7 0.2 -0.7"
        light_diff = "0.75 0.56 0.38"
        head_amb = "0.18 0.16 0.22"
        cam_y = -0.74
        cam_z = 0.62
        xyaxes = "1 0 0 0 0.54 0.84"  # steeper downward look (~33 deg)
        t_rgb1, t_rgb2 = "0.11 0.13 0.15", "0.15 0.17 0.20"

    return f"""
<mujoco model="ch02_textured_tabletop">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{IMG_SIZE}" offheight="{IMG_SIZE}"/>
    <headlight diffuse="0.35 0.35 0.35" ambient="{head_amb}" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="table_tex" type="2d" builtin="checker" rgb1="{t_rgb1}" rgb2="{t_rgb2}" width="256" height="256"/>
    <texture name="box_tex" type="2d" builtin="checker" rgb1="0.72 0.32 0.24" rgb2="0.45 0.18 0.14" width="128" height="128"/>
    <texture name="cyl_tex" type="2d" builtin="gradient" rgb1="0.18 0.58 0.72" rgb2="0.12 0.32 0.48" width="128" height="128"/>
    <texture name="sph_tex" type="2d" builtin="checker" rgb1="0.82 0.66 0.22" rgb2="0.58 0.44 0.14" width="128" height="128"/>
    <texture name="cap_tex" type="2d" builtin="gradient" rgb1="0.26 0.72 0.36" rgb2="0.14 0.42 0.22" width="128" height="128"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" reflectance="0.08"/>
    <material name="box_mat" texture="box_tex" texrepeat="2 2"/>
    <material name="cyl_mat" texture="cyl_tex" texrepeat="2 2"/>
    <material name="sph_mat" texture="sph_tex" texrepeat="3 3"/>
    <material name="cap_mat" texture="cap_tex" texrepeat="2 2"/>
  </asset>

  <worldbody>
    <light pos="{light_pos}" dir="{light_dir}" diffuse="{light_diff}" castshadow="true"/>
    <camera name="left_cam"  pos="{-BASELINE_M/2:.4f} {cam_y:.4f} {cam_z:.4f}" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>
    <camera name="right_cam" pos="{+BASELINE_M/2:.4f} {cam_y:.4f} {cam_z:.4f}" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>

    <geom name="table" type="box" pos="0 0.15 -0.02" size="0.85 0.65 0.02" material="table_mat"/>

    <body name="obj_box" pos="-0.15 0.10 0.05" mocap="true">
      <geom name="geom_box" type="box" size="0.052 0.052 0.052" material="box_mat"/>
    </body>
    <body name="obj_cyl" pos="0.15 0.10 0.06" mocap="true">
      <geom name="geom_cyl" type="cylinder" size="0.044 0.062" material="cyl_mat"/>
    </body>
    <body name="obj_sph" pos="-0.05 0.28 0.052" mocap="true">
      <geom name="geom_sph" type="sphere" size="0.054" material="sph_mat"/>
    </body>
    <body name="obj_cap" pos="0.10 0.28 0.055" mocap="true">
      <geom name="geom_cap" type="capsule" size="0.036 0.048" material="cap_mat"/>
    </body>
  </worldbody>
</mujoco>
"""


def _euler_to_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def render_split(n_scenes: int, seed: int, ood: bool) -> list[dict]:
    """Render `n_scenes` paired MuJoCo stereo scenes with exact GT seg & depth maps."""
    rng = random.Random(seed)
    model = mujoco.MjModel.from_xml_string(_make_mujoco_xml(ood=ood))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=IMG_SIZE, width=IMG_SIZE)

    body_names = ("obj_box", "obj_cyl", "obj_sph", "obj_cap")
    geom_names = ("geom_box", "geom_cyl", "geom_sph", "geom_cap")
    z_heights = (0.052, 0.062, 0.054, 0.084)
    mocap_ids = [model.body(b).mocapid[0] for b in body_names]
    geom_ids = [model.geom(g).id for g in geom_names]
    gid_to_cls = {gid: i + 1 for i, gid in enumerate(geom_ids)}

    cam_l_id = model.camera("left_cam").id

    dataset: list[dict] = []
    try:
        for _ in range(n_scenes):
            # Place all 4 objects on the tabletop (tighter clustering in OOD for occlusion!).
            placed: list[tuple[float, float]] = []
            centers_w: dict[int, tuple[float, float, float]] = {}
            for idx, (mid, zh) in enumerate(zip(mocap_ids, z_heights)):
                for _attempt in range(30):
                    x = rng.uniform(-0.24, 0.24)
                    y = rng.uniform(-0.04, 0.34) if not ood else rng.uniform(-0.02, 0.30)
                    min_sep = 0.115 if ood else 0.135
                    if all(math.hypot(x - px, y - py) >= min_sep for px, py in placed):
                        break
                placed.append((x, y))
                data.mocap_pos[mid] = [x, y, zh]
                data.mocap_quat[mid] = _euler_to_quat(rng.uniform(0.0, 2.0 * math.pi))
                centers_w[idx + 1] = (x, y, zh)

            mujoco.mj_forward(model, data)

            # 1) Left & right RGB
            renderer.disable_depth_rendering()
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera="left_cam")
            l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam")
            r_rgb = renderer.render().copy()

            # 2) Scoring-only exact GT segmentation (left view)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="left_cam")
            seg_raw = renderer.render().copy()  # (H, W, 2): [:,:,0] is geom id when type==geom
            renderer.disable_segmentation_rendering()
            gt_seg = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.int64)
            is_geom = seg_raw[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            for gid, cls_id in gid_to_cls.items():
                gt_seg[is_geom & (seg_raw[:, :, 0] == gid)] = cls_id

            # 3) Scoring-only exact GT metric depth along left camera optical axis
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera="left_cam")
            gt_depth = renderer.render().copy().astype(np.float32)  # meters!
            renderer.disable_depth_rendering()

            # Exact left camera pose (for converting stereo camera-frame 3D -> world frame)
            cam_pos = data.cam_xpos[cam_l_id].copy().astype(np.float64)
            cam_mat = data.cam_xmat[cam_l_id].reshape(3, 3).copy().astype(np.float64)

            dataset.append(
                {
                    "l_rgb": l_rgb,
                    "r_rgb": r_rgb,
                    "gt_seg": gt_seg,
                    "gt_depth": gt_depth,
                    "centers_w": centers_w,
                    "cam_pos": cam_pos,
                    "cam_mat": cam_mat,
                }
            )
    finally:
        renderer.close()

    return dataset


# ---------------------------------------------------------------------------
# Feature Extraction: Classical RGB vs Frozen DINOv2 (Early / Last / Parallel)
# ---------------------------------------------------------------------------

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def _classical_patch_features(rgb_u8: np.ndarray) -> np.ndarray:
    """Extract (GRID, GRID, 15) classical patch descriptors: mean RGB, std RGB,
    mean |gx|, |gy|, luma percentiles, and normalized (u, v) coords.
    """
    rgb = rgb_u8.astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))

    # Reshape into (GRID, PATCH, GRID, PATCH, ...)
    r_p = rgb.reshape(GRID, PATCH, GRID, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(GRID, GRID, PATCH * PATCH, 3)
    gx_p = gx.reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, PATCH * PATCH)
    gy_p = gy.reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, PATCH * PATCH)

    mean_rgb = r_p.mean(axis=2)          # (16, 16, 3)
    std_rgb = r_p.std(axis=2)            # (16, 16, 3)
    min_rgb = r_p.min(axis=2)            # (16, 16, 3)
    max_rgb = r_p.max(axis=2)            # (16, 16, 3)
    g_feat = np.stack([gx_p.mean(axis=2), gy_p.mean(axis=2), np.sqrt(gx_p**2 + gy_p**2).max(axis=2)], axis=2)
    return np.concatenate([mean_rgb, std_rgb, min_rgb, max_rgb, g_feat], axis=2).astype(np.float32)


def extract_all_features(dataset: list[dict], model: nn.Module, device: torch.device) -> tuple[dict[str, list[dict]], dict[str, float]]:
    """Run frozen DINOv2 (on MPS) and classical RGB extractor across all scenes."""
    mean_t = IMAGENET_MEAN.to(device)
    std_t = IMAGENET_STD.to(device)

    feats_by_variant: dict[str, list[dict]] = {v: [] for v in VARIANTS}
    t_dino = 0.0
    t_cls = 0.0

    # Warmup MPS once
    with torch.no_grad():
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device)
        _ = model.forward_intermediates(dummy, indices=[3, 7, 11], intermediates_only=True)
        if device.type == "mps":
            torch.mps.synchronize()

    for sample in dataset:
        # Classical features
        t0 = time.perf_counter()
        cl_l = _classical_patch_features(sample["l_rgb"])
        cl_r = _classical_patch_features(sample["r_rgb"])
        t_cls += time.perf_counter() - t0
        feats_by_variant["classical_rgb"].append({"l": cl_l, "r": cl_r})

        # Frozen DINOv2 ViT-S/14 with registers: extract blocks [3, 7, 11] in ONE pass!
        batch = np.stack([sample["l_rgb"], sample["r_rgb"]], axis=0)  # (2, H, W, 3)
        x = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(device) / 255.0
        x = (x - mean_t) / std_t

        t1 = time.perf_counter()
        with torch.no_grad():
            b3, b7, b11 = model.forward_intermediates(x, indices=[3, 7, 11], intermediates_only=True)
            if device.type == "mps":
                torch.mps.synchronize()
        t_dino += time.perf_counter() - t1

        # Convert (2, C, 16, 16) -> (16, 16, C) float32 on CPU
        def _to_hwc(t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
            arr = t.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
            return arr[0], arr[1]

        l3, r3 = _to_hwc(b3)
        l7, r7 = _to_hwc(b7)
        l11, r11 = _to_hwc(b11)

        # Normalize each layer before parallel concatenation so early/mid/late contribute evenly!
        def _l2(a: np.ndarray) -> np.ndarray:
            return a / np.maximum(1e-6, np.linalg.norm(a, axis=-1, keepdims=True))

        l_par = np.concatenate([_l2(l3), _l2(l7), _l2(l11)], axis=-1)
        r_par = np.concatenate([_l2(r3), _l2(r7), _l2(r11)], axis=-1)

        feats_by_variant["dinov2_early_b3"].append({"l": _l2(l3), "r": _l2(r3)})
        feats_by_variant["dinov2_last_b11"].append({"l": _l2(l11), "r": _l2(r11)})
        feats_by_variant["dinov2_last_b11_gated"].append({"l": _l2(l11), "r": _l2(r11), "l_gate": _l2(l11)})
        feats_by_variant["dinov2_parallel_naive"].append({"l": l_par, "r": r_par})
        feats_by_variant["dinov2_parallel_topdown_gated"].append({"l": l_par, "r": r_par, "l_gate": _l2(l11)})

    n_imgs = len(dataset) * 2
    timings = {
        "classical_ms_per_img": (t_cls / max(1, n_imgs)) * 1000.0,
        "dinov2_mps_ms_per_img": (t_dino / max(1, n_imgs)) * 1000.0,
    }
    return feats_by_variant, timings


# ---------------------------------------------------------------------------
# Downsample GT to 16x16 patch grid for linear probe training & scoring
# ---------------------------------------------------------------------------

def _patch_gt_targets(dataset: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return (patch_seg [N, 16, 16], patch_depth [N, 16, 16])."""
    segs = []
    deps = []
    for s in dataset:
        seg = s["gt_seg"].reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, PATCH * PATCH)
        # Foreground-priority mode: if >= 25% of patch is an object class, assign dominant object class!
        p_seg = np.zeros((GRID, GRID), dtype=np.int64)
        for y in range(GRID):
            for x in range(GRID):
                vals = seg[y, x]
                fg = vals[vals > 0]
                if fg.size >= int(0.25 * PATCH * PATCH):
                    counts = np.bincount(fg, minlength=NUM_CLASSES)
                    p_seg[y, x] = int(np.argmax(counts))
        segs.append(p_seg)

        dep = s["gt_depth"].reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, PATCH * PATCH)
        p_dep = np.zeros((GRID, GRID), dtype=np.float32)
        for y in range(GRID):
            for x in range(GRID):
                dvals = dep[y, x]
                svals = seg[y, x]
                # For foreground patches, take median strictly over object pixels
                # (excludes 107m infinite background sky on object border patches!).
                if p_seg[y, x] > 0:
                    p_dep[y, x] = float(np.median(dvals[svals > 0]))
                else:
                    p_dep[y, x] = float(np.median(dvals))
        deps.append(p_dep)
    return np.stack(segs, axis=0), np.stack(deps, axis=0)


# ---------------------------------------------------------------------------
# Task A & B: Linear Probes (Semantic Segmentation + Monocular Metric Depth)
# ---------------------------------------------------------------------------

def _train_and_eval_probes(
    train_x: np.ndarray,
    train_seg: np.ndarray,
    train_dep: np.ndarray,
    eval_splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
    train_gate_x: np.ndarray | None = None,
    eval_gate_x: dict[str, np.ndarray] | None = None,
) -> tuple[dict, nn.Module]:
    """Train lightweight linear heads (frozen backbone!) with 1 seed and return metrics.

    When `train_gate_x` (late-layer B11) is provided, trains a top-down binary
    foreground/background gate on B11 (Passingham Ch 2 feedback: invariant higher
    area gates lighting-sensitive early features!) and uses parallel B3+B7+B11 for
    fine-grained object identity & spatial boundaries.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_tr, _, _, c_dim = train_x.shape
    X_tr = torch.from_numpy(train_x.reshape(-1, c_dim))
    Y_seg = torch.from_numpy(train_seg.reshape(-1))
    Y_dep = torch.from_numpy(train_dep.reshape(-1, 1))
    fg_tr = Y_seg > 0

    # Standardize features strictly using TRAIN statistics (zero test leakage!).
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    X_tr_n = (X_tr - mu) / sd

    # 1) Semantic linear probe (stronger L2 regularization prevents overfitting 1152-dim probes)
    seg_head = nn.Linear(c_dim, NUM_CLASSES)
    cls_counts = torch.bincount(Y_seg, minlength=NUM_CLASSES).float().clamp_min(1.0)
    cls_weights = (cls_counts.sum() / (NUM_CLASSES * cls_counts)).clamp_max(4.0)
    opt_s = torch.optim.AdamW(seg_head.parameters(), lr=2e-2, weight_decay=2e-1)
    for _ in range(180):
        opt_s.zero_grad()
        loss = F.cross_entropy(seg_head(X_tr_n), Y_seg, weight=cls_weights)
        loss.backward()
        opt_s.step()

    # Optional top-down late-layer foreground gate (B11 -> fg/bg probability)
    gate_head = None
    g_mu = g_sd = None
    if train_gate_x is not None:
        gc = train_gate_x.shape[-1]
        Xg_tr = torch.from_numpy(train_gate_x.reshape(-1, gc))
        g_mu = Xg_tr.mean(dim=0, keepdim=True)
        g_sd = Xg_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
        Xg_n = (Xg_tr - g_mu) / g_sd
        Y_fg = fg_tr.float().unsqueeze(1)
        gate_head = nn.Linear(gc, 1)
        # Balanced pos_weight so foreground recall stays high without bg hallucinations
        pos_w = torch.tensor([3.0])
        opt_g = torch.optim.AdamW(gate_head.parameters(), lr=2e-2, weight_decay=2e-1)
        for _ in range(160):
            opt_g.zero_grad()
            loss_g = F.binary_cross_entropy_with_logits(gate_head(Xg_n), Y_fg, pos_weight=pos_w)
            loss_g.backward()
            opt_g.step()
        gate_head.eval()

    # 2) Metric depth ridge/linear probe on foreground object patches (closed-form ridge = exact!)
    Xf = X_tr_n[fg_tr].numpy().astype(np.float64)
    Yf = Y_dep[fg_tr].numpy().astype(np.float64)
    Xf_b = np.concatenate([Xf, np.ones((Xf.shape[0], 1), dtype=np.float64)], axis=1)
    lam = 60.0
    reg = lam * np.eye(Xf_b.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    w_dep = np.linalg.solve(Xf_b.T @ Xf_b + reg, Xf_b.T @ Yf)

    out: dict = {}
    seg_head.eval()
    for sname, (ex, eseg, edep) in eval_splits.items():
        X_e = (torch.from_numpy(ex.reshape(-1, c_dim)) - mu) / sd
        with torch.no_grad():
            logits = seg_head(X_e)
            if gate_head is not None and eval_gate_x is not None:
                Xg_e = (torch.from_numpy(eval_gate_x[sname].reshape(-1, g_mu.shape[1])) - g_mu) / g_sd
                fg_prob = torch.sigmoid(gate_head(Xg_e)).squeeze(1)
                # Top-down gate: suppress early-layer background hallucinations where B11 says bg!
                fg_cls = 1 + logits[:, 1:].argmax(dim=1)
                # Combine B11 top-down gate with parallel seg head (both must agree or high fg_prob)
                par_fg = logits.argmax(dim=1) > 0
                is_fg = (fg_prob >= 0.50) & (par_fg | (fg_prob >= 0.72))
                pred_seg = torch.where(is_fg, fg_cls, torch.zeros_like(fg_cls)).numpy()
            else:
                pred_seg = logits.argmax(dim=1).numpy()
        gt_s = eseg.reshape(-1)
        gt_d = edep.reshape(-1)

        # Foreground mIoU (classes 1..4)
        ious = []
        for cls_id in range(1, NUM_CLASSES):
            inter = int(((pred_seg == cls_id) & (gt_s == cls_id)).sum())
            union = int(((pred_seg == cls_id) | (gt_s == cls_id)).sum())
            if union > 0:
                ious.append(inter / union)
        fg_miou = float(statistics.mean(ious)) if ious else 0.0

        # Foreground object-patch classification accuracy
        fg_mask = gt_s > 0
        fg_acc = float((pred_seg[fg_mask] == gt_s[fg_mask]).mean()) if fg_mask.any() else 0.0

        # Monocular metric depth error on foreground patches
        Xe_f = X_e[fg_mask].numpy().astype(np.float64)
        Xe_fb = np.concatenate([Xe_f, np.ones((Xe_f.shape[0], 1), dtype=np.float64)], axis=1)
        pred_d = (Xe_fb @ w_dep).reshape(-1)
        d_err = np.abs(pred_d - gt_d[fg_mask])
        out[sname] = {
            "fg_miou": fg_miou,
            "fg_cls_acc": fg_acc,
            "mono_depth_med_err_m": float(np.median(d_err)),
            "mono_depth_mae_m": float(np.mean(d_err)),
            "pred_seg_grid": pred_seg.reshape(ex.shape[0], GRID, GRID),
        }
    return out, seg_head


# ---------------------------------------------------------------------------
# Task C: Zero-Shot Cross-View Stereo 3D Localization from Frozen Patch Tokens!
# ---------------------------------------------------------------------------

def _eval_zero_shot_stereo_3d(
    dataset: list[dict],
    feats: list[dict],
    pred_seg_grids: np.ndarray,
) -> dict:
    """Match predicted object patches between left & right views strictly along the
    same horizontal epipolar row using cosine similarity of FROZEN patch features!
    Zero stereo training — tests true spatial precision of frozen features.
    """
    errs_m: list[float] = []
    total_objs = 0

    for idx, (sample, fpair) in enumerate(zip(dataset, feats)):
        fl = fpair["l"]  # (16, 16, C)
        fr = fpair["r"]
        # Ensure L2 normalized for cosine similarity
        fl_n = fl / np.maximum(1e-6, np.linalg.norm(fl, axis=-1, keepdims=True))
        fr_n = fr / np.maximum(1e-6, np.linalg.norm(fr, axis=-1, keepdims=True))
        p_seg = pred_seg_grids[idx]  # (16, 16)

        cam_pos = sample["cam_pos"]
        cam_mat = sample["cam_mat"]  # columns = [right, up, -forward] in MuJoCo world!

        for cls_id in range(1, NUM_CLASSES):
            gt_w = sample["centers_w"][cls_id]
            total_objs += 1
            ys, xs = np.nonzero(p_seg == cls_id)
            if ys.size == 0:
                continue

            # For each predicted patch (y, x) in left view, find best matching right patch
            # along the SAME row y with positive disparity (xr <= x) + quadratic sub-patch fit!
            disp_votes: list[float] = []
            for y, x in zip(ys.tolist(), xs.tolist()):
                if x < 1:
                    continue
                sims = fr_n[y, : x + 1] @ fl_n[y, x]  # (x+1,)
                # Restrict disparity to physically plausible range [1..7] patches (= [14..98] px)
                lo = max(0, x - 7)
                hi = max(lo + 1, x)  # strictly xr < x -> disp >= 1 patch
                sub = sims[lo:hi]
                if sub.size == 0:
                    continue
                best_k = int(np.argmax(sub))
                xr = lo + best_k
                if float(sub[best_k]) < 0.45:
                    continue
                # Quadratic sub-patch refinement
                xr_f = float(xr)
                if 0 < best_k < sub.size - 1:
                    s0, s1, s2 = float(sub[best_k - 1]), float(sub[best_k]), float(sub[best_k + 1])
                    denom = s0 - 2.0 * s1 + s2
                    if abs(denom) > 1e-4:
                        xr_f += max(-0.5, min(0.5, 0.5 * (s0 - s2) / denom))
                disp_px = (float(x) - xr_f) * PATCH
                if disp_px > 4.0:
                    disp_votes.append(disp_px)

            if not disp_votes:
                continue
            med_disp = float(statistics.median(disp_votes))
            depth = FOCAL_PX * BASELINE_M / med_disp
            u_c = (float(xs.mean()) + 0.5) * PATCH
            v_c = (float(ys.mean()) + 0.5) * PATCH
            # Back-project in MuJoCo left camera frame: x_c right, y_c up, z_c = -depth!
            x_c = (u_c - IMG_SIZE / 2.0) * depth / FOCAL_PX
            y_c = -(v_c - IMG_SIZE / 2.0) * depth / FOCAL_PX
            z_c = -depth
            pred_w = cam_pos + cam_mat @ np.array([x_c, y_c, z_c], dtype=np.float64)
            errs_m.append(math.dist(tuple(pred_w.tolist()), gt_w))

    return {
        "localized": len(errs_m),
        "total": total_objs,
        "coverage": len(errs_m) / max(1, total_objs),
        "stereo_3d_med_err_m": statistics.median(errs_m) if errs_m else None,
        "stereo_3d_p90_err_m": sorted(errs_m)[math.ceil(0.9 * len(errs_m)) - 1] if errs_m else None,
        "within_10cm_rate": sum(e <= 0.10 for e in errs_m) / max(1, total_objs),
    }


# ---------------------------------------------------------------------------
# Diagnostic Visualization (ID vs OOD + Segmentation & PCA of DINOv2)
# ---------------------------------------------------------------------------

def save_diagnostic_figure(
    path: str,
    val_id: list[dict],
    test_ood: list[dict],
    preds_by_variant: dict[str, dict[str, np.ndarray]],
) -> None:
    from PIL import Image, ImageDraw

    cls_colors = np.array(
        [
            [20, 22, 28],     # bg
            [220, 85, 70],    # box
            [55, 190, 225],   # cylinder
            [240, 195, 65],   # sphere
            [80, 220, 105],   # capsule
        ],
        dtype=np.uint8,
    )

    def _seg_img(grid: np.ndarray) -> Image.Image:
        arr = cls_colors[grid]
        return Image.fromarray(arr, mode="RGB").resize((IMG_SIZE, IMG_SIZE), resample=Image.Resampling.NEAREST)

    rows = [
        ("In-Dist (val_id)", val_id[0], "val_id"),
        ("Out-of-Dist (unseen light+angle)", test_ood[0], "test_ood"),
    ]
    col_titles = [
        "1. MuJoCo RGB",
        "2. Ground Truth",
        "3. Classical RGB",
        "4. DINOv2 Last (B11)",
        "5. DINOv2 Parallel + Gate",
    ]
    pad, header = 8, 22
    out = Image.new("RGB", (5 * IMG_SIZE + 6 * pad, 2 * (IMG_SIZE + header) + 3 * pad), (12, 14, 20))
    od = ImageDraw.Draw(out)

    for r_i, (r_label, sample, split_key) in enumerate(rows):
        gt_grid = _patch_gt_targets([sample])[0][0]
        imgs = [
            Image.fromarray(sample["l_rgb"], mode="RGB"),
            _seg_img(gt_grid),
            _seg_img(preds_by_variant["classical_rgb"][split_key][0]),
            _seg_img(preds_by_variant["dinov2_last_b11"][split_key][0]),
            _seg_img(preds_by_variant["dinov2_parallel_topdown_gated"][split_key][0]),
        ]
        for c_i, (im, ct) in enumerate(zip(imgs, col_titles)):
            ox = pad + c_i * (IMG_SIZE + pad)
            oy = pad + r_i * (IMG_SIZE + header + pad)
            title = f"{ct}" if r_i == 0 else (r_label if c_i == 0 else ct)
            od.text((ox + 2, oy + 4), title, fill=(235, 240, 248))
            out.paste(im, (ox, oy + header))
    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-scenes", type=int, default=60)
    parser.add_argument("--eval-scenes", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--save-figure", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 1) Render MuJoCo 3D splits (train, val_id, test_ood)
    train_ds = render_split(args.train_scenes, seed=100, ood=False)
    val_id_ds = render_split(args.eval_scenes, seed=200, ood=False)
    test_ood_ds = render_split(args.eval_scenes, seed=300, ood=True)

    # 2) Load frozen DINOv2 ViT-S/14 with 4 register tokens
    model = timm.create_model(MODEL_NAME, pretrained=True, img_size=IMG_SIZE).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    param_count = sum(p.numel() for p in model.parameters())

    # 3) Extract features once per split (frozen backbone!)
    tr_feats, _ = extract_all_features(train_ds, model, device)
    id_feats, timings_id = extract_all_features(val_id_ds, model, device)
    ood_feats, _ = extract_all_features(test_ood_ds, model, device)

    tr_seg, tr_dep = _patch_gt_targets(train_ds)
    id_seg, id_dep = _patch_gt_targets(val_id_ds)
    ood_seg, ood_dep = _patch_gt_targets(test_ood_ds)

    results: dict = {}
    vis_preds: dict[str, dict[str, np.ndarray]] = {}

    for variant in VARIANTS:
        tr_x = np.stack([f["l"] for f in tr_feats[variant]], axis=0)
        id_x = np.stack([f["l"] for f in id_feats[variant]], axis=0)
        ood_x = np.stack([f["l"] for f in ood_feats[variant]], axis=0)

        eval_splits = {
            "val_id": (id_x, id_seg, id_dep),
            "test_ood": (ood_x, ood_seg, ood_dep),
        }

        tr_gate = np.stack([f["l_gate"] for f in tr_feats[variant]], axis=0) if "l_gate" in tr_feats[variant][0] else None
        ev_gate = (
            {
                "val_id": np.stack([f["l_gate"] for f in id_feats[variant]], axis=0),
                "test_ood": np.stack([f["l_gate"] for f in ood_feats[variant]], axis=0),
            }
            if tr_gate is not None
            else None
        )

        per_seed = {"val_id": [], "test_ood": []}
        last_preds = {}
        for s_i in range(args.seeds):
            out_s, _ = _train_and_eval_probes(tr_x, tr_seg, tr_dep, eval_splits, seed=7 + s_i, train_gate_x=tr_gate, eval_gate_x=ev_gate)
            for sk in ("val_id", "test_ood"):
                st_res = _eval_zero_shot_stereo_3d(
                    val_id_ds if sk == "val_id" else test_ood_ds,
                    id_feats[variant] if sk == "val_id" else ood_feats[variant],
                    out_s[sk]["pred_seg_grid"],
                )
                row = {
                    "fg_miou": out_s[sk]["fg_miou"],
                    "fg_cls_acc": out_s[sk]["fg_cls_acc"],
                    "mono_depth_med_err_m": out_s[sk]["mono_depth_med_err_m"],
                    "mono_depth_mae_m": out_s[sk]["mono_depth_mae_m"],
                    "stereo_3d_med_err_m": st_res["stereo_3d_med_err_m"],
                    "stereo_3d_p90_err_m": st_res["stereo_3d_p90_err_m"],
                    "stereo_within_10cm": st_res["within_10cm_rate"],
                    "stereo_coverage": st_res["coverage"],
                }
                per_seed[sk].append(row)
                if s_i == 0:
                    last_preds[sk] = out_s[sk]["pred_seg_grid"]

        vis_preds[variant] = last_preds

        def _agg(rows: list[dict]) -> dict:
            agg = {}
            for k in rows[0]:
                vals = [r[k] for r in rows if r[k] is not None]
                agg[k + "_mean"] = statistics.mean(vals) if vals else None
                agg[k + "_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return agg

        results[variant] = {
            "feature_dim": int(tr_x.shape[-1]),
            "val_id": _agg(per_seed["val_id"]),
            "test_ood": _agg(per_seed["test_ood"]),
        }

    if args.save_figure:
        save_diagnostic_figure(args.save_figure, val_id_ds, test_ood_ds, vis_preds)

    payload = {
        "backbone": MODEL_NAME,
        "backbone_params_m": round(param_count / 1e6, 2),
        "device": str(device),
        "img_size": IMG_SIZE,
        "patch_grid": GRID,
        "train_scenes": args.train_scenes,
        "eval_scenes": args.eval_scenes,
        "probe_seeds": args.seeds,
        "timings": timings_id,
        "results": results,
    }
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
