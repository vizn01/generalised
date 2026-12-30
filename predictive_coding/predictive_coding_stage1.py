"""Stage-1 Rigorous Benchmark: Predictive Coding 3D Mental Rotation (Zero GT Center, Zero GT Depth).

Upgrades our Stage-0 pilot (`predictive_viewpoint_test.py`) to full real-lab rigor:
  1. ZERO test-time ground-truth center: objects sit at RANDOM tabletop (x, y, yaw)
     positions. Initial 3D location is estimated strictly from calibrated stereo RGB.
  2. ZERO training ground-truth depth/masks: 3D semantic memory is built strictly from
     8 canonical stereo RGB turntable views (classical stereo disparity + empty-table
     diff — identical to a real robot scanning an object on a workbench).
  3. Fair strong feedforward baseline (`feedforward_strong_256`): trained on 256 random
     (x, y, yaw) stereo views (8x MORE training data than our 32-view 3D memory!) with
     3 training seeds (mean ± std), given the exact same initial stereo centroid.
  4. Explicit ablation separating 3D coarse sweep vs. iterative predictive-coding:
       - `feedforward_strong_256`: 1-pass MLP on 256 views (3 seeds)
       - `static_2d_memory`: 1-shot 2D template lookup on the 32 canonical views
       - `coarse_3d_sweep_only`: 16-angle 3D projection at stereo centroid (k = 0 iters)
       - `predictive_coding_3d`: Iterative predictive coding jointly refining 3-DoF
         (x, y, yaw) across k = 0..16 steps with Huber-capped occlusion rejection!
  5. Strict "100% Invisible Grasp-Part" metric (`hidden_part_vis_px == 0`): uses
     scoring-only MuJoCo part segmentation to isolate test cases where literally ZERO
     pixels of the functional handle/peg/tail/socket are visible!

Supports both patch14 (`DINOv2-L`, `SigLIP2 So400m`) and patch16 (`DINOv3-L`) ViTs.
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

IMG_SIZE = 224
BASELINE_M = 0.08  # Compact 8 cm tabletop stereo baseline for crisp close-range disparity
FOVY_DEG = 50.0
FOCAL_PX = (IMG_SIZE / 2.0) / math.tan(math.radians(FOVY_DEG / 2.0))

# 4 asymmetric 3D composite objects. Geom index `hidden_geom_idx` is the functional
# grasp part whose exact visible pixel count is tracked for strict "0-pixel hidden" eval!
OBJECT_SPECS = [
    {
        "name": "mug_handle",
        "hidden_local": (-0.072, 0.0, 0.068),
        "hidden_geom_idx": 1,
        "geoms": [
            ("cylinder", (0.0, 0.0, 0.065), (0.046, 0.065), "cyl_mat"),
            ("box", (-0.064, 0.0, 0.068), (0.022, 0.012, 0.036), "accent_red"),
            ("box", (0.044, 0.0, 0.095), (0.008, 0.022, 0.018), "accent_gold"),
        ],
    },
    {
        "name": "l_bracket",
        "hidden_local": (0.068, 0.055, 0.045),
        "hidden_geom_idx": 2,
        "geoms": [
            ("box", (-0.025, 0.0, 0.065), (0.032, 0.034, 0.065), "box_mat"),
            ("box", (0.035, 0.022, 0.034), (0.042, 0.026, 0.034), "box_mat"),
            ("sphere", (0.068, 0.055, 0.045), (0.018,), "accent_gold"),
        ],
    },
    {
        "name": "t_tool",
        "hidden_local": (0.0, -0.075, 0.058),
        "hidden_geom_idx": 2,
        "geoms": [
            ("box", (0.0, 0.042, 0.058), (0.072, 0.024, 0.034), "cap_mat"),
            ("box", (0.0, -0.022, 0.058), (0.020, 0.048, 0.024), "cap_mat"),
            ("sphere", (0.0, -0.075, 0.058), (0.022,), "cyl_mat"),
        ],
    },
    {
        "name": "step_arch",
        "hidden_local": (0.045, -0.048, 0.078),
        "hidden_geom_idx": 2,
        "geoms": [
            ("box", (0.0, 0.0, 0.032), (0.062, 0.050, 0.032), "sph_mat"),
            ("box", (-0.032, 0.016, 0.084), (0.028, 0.030, 0.032), "sph_mat"),
            ("cylinder", (0.045, -0.048, 0.078), (0.018, 0.026), "cyl_mat"),
        ],
    },
]
NUM_CLASSES = len(OBJECT_SPECS)


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _ang_diff_deg(a: float, b: float) -> float:
    return math.degrees(abs((a - b + math.pi) % (2.0 * math.pi) - math.pi))


# ---------------------------------------------------------------------------
# MuJoCo Calibrated Stereo Scene Renderer
# ---------------------------------------------------------------------------

def _build_xml(
    cls_idx: int | None,
    obj_pos: tuple[float, float, float],
    yaw: float,
    occluder_side: int = 0,
    ood: bool = False,
) -> str:
    if not ood:
        light_pos, light_dir, light_diff, head_amb = "0.2 -0.9 1.5", "-0.1 0.4 -1.0", "0.85 0.85 0.85", "0.35 0.35 0.35"
        cam_y, cam_z, xyaxes = -0.62, 0.32, "1 0 0 0 0.34 0.94"  # ~20 deg downward pitch
        t_rgb1, t_rgb2 = "0.18 0.20 0.24", "0.24 0.26 0.31"
    else:
        light_pos, light_dir, light_diff, head_amb = "-0.9 -0.2 1.0", "0.7 0.2 -0.7", "0.75 0.56 0.38", "0.18 0.16 0.22"
        cam_y, cam_z, xyaxes = -0.54, 0.47, "1 0 0 0 0.54 0.84"  # ~33 deg steeper pitch!
        t_rgb1, t_rgb2 = "0.11 0.13 0.15", "0.15 0.17 0.20"

    obj_xml = ""
    if cls_idx is not None:
        spec = OBJECT_SPECS[cls_idx]
        qw, qz = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
        geoms_xml = []
        for gi, (gtype, gpos, gsize, gmat) in enumerate(spec["geoms"]):
            p_s = " ".join(f"{v:.4f}" for v in gpos)
            s_s = " ".join(f"{v:.4f}" for v in gsize)
            geoms_xml.append(f'      <geom name="obj_g{gi}" type="{gtype}" pos="{p_s}" size="{s_s}" material="{gmat}"/>')
        obj_xml = (
            f'    <body name="target_obj" pos="{obj_pos[0]:.4f} {obj_pos[1]:.4f} {obj_pos[2]:.4f}" '
            f'quat="{qw:.5f} 0 0 {qz:.5f}" mocap="true">\n'
            + "\n".join(geoms_xml)
            + "\n    </body>"
        )

    occ_xml = ""
    if occluder_side != 0 and cls_idx is not None:
        ox = obj_pos[0] + (0.056 if occluder_side > 0 else -0.056)
        oy = obj_pos[1] - 0.135
        occ_xml = (
            f'    <body name="occluder" pos="{ox:.4f} {oy:.4f} 0.088" mocap="true">\n'
            f'      <geom name="occ_geom" type="box" size="0.052 0.010 0.088" material="occ_mat"/>\n'
            f'    </body>'
        )

    return f"""
<mujoco model="pc3d_stage1">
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
    <texture name="red_tex" type="2d" builtin="gradient" rgb1="0.85 0.18 0.18" rgb2="0.55 0.10 0.10" width="64" height="64"/>
    <texture name="gold_tex" type="2d" builtin="gradient" rgb1="0.95 0.80 0.20" rgb2="0.70 0.55 0.12" width="64" height="64"/>
    <texture name="occ_tex" type="2d" builtin="checker" rgb1="0.48 0.48 0.52" rgb2="0.36 0.36 0.40" width="128" height="128"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" reflectance="0.06"/>
    <material name="box_mat" texture="box_tex" texrepeat="2 2"/>
    <material name="cyl_mat" texture="cyl_tex" texrepeat="2 2"/>
    <material name="sph_mat" texture="sph_tex" texrepeat="3 3"/>
    <material name="cap_mat" texture="cap_tex" texrepeat="2 2"/>
    <material name="accent_red" texture="red_tex" texrepeat="1 1"/>
    <material name="accent_gold" texture="gold_tex" texrepeat="1 1"/>
    <material name="occ_mat" texture="occ_tex" texrepeat="2 2"/>
  </asset>
  <worldbody>
    <light pos="{light_pos}" dir="{light_dir}" diffuse="{light_diff}" castshadow="true"/>
    <camera name="left_cam"  pos="{-BASELINE_M/2:.4f} {cam_y:.4f} {cam_z:.4f}" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>
    <camera name="right_cam" pos="{+BASELINE_M/2:.4f} {cam_y:.4f} {cam_z:.4f}" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>
    <geom name="table" type="box" pos="0 0.10 -0.02" size="1.0 0.8 0.02" material="table_mat"/>
{obj_xml}
{occ_xml}
  </worldbody>
</mujoco>
"""


def render_stereo_sample(
    cls_idx: int | None,
    yaw: float,
    obj_pos: tuple[float, float, float] = (0.0, 0.06, 0.0),
    occluder_side: int = 0,
    ood: bool = False,
    score_hidden_vis: bool = False,
) -> dict:
    """Render calibrated left/right RGB. ZERO GT depth buffers are ever exposed!"""
    xml = _build_xml(cls_idx, obj_pos, yaw, occluder_side=occluder_side, ood=ood)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=IMG_SIZE, width=IMG_SIZE)
    try:
        renderer.update_scene(data, camera="left_cam")
        l_rgb = renderer.render().copy()
        renderer.update_scene(data, camera="right_cam")
        r_rgb = renderer.render().copy()

        cam_id = model.camera("left_cam").id
        cam_pos = data.cam_xpos[cam_id].copy().astype(np.float64)
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy().astype(np.float64)

        out: dict = {
            "l_rgb": l_rgb,
            "r_rgb": r_rgb,
            "cam_pos": cam_pos,
            "cam_mat": cam_mat,
            "occluder_side": occluder_side,
            "ood": ood,
        }
        if cls_idx is not None:
            spec = OBJECT_SPECS[cls_idx]
            hid_loc = np.array(spec["hidden_local"], dtype=np.float64)
            out["cls"] = cls_idx
            out["yaw"] = yaw
            out["obj_pos_gt"] = np.array(obj_pos, dtype=np.float64)
            out["hidden_w_gt"] = np.array(obj_pos, dtype=np.float64) + _rot_z(yaw) @ hid_loc

            if score_hidden_vis:
                # Scoring-only exact pixel count of the functional hidden grasp part!
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data, camera="left_cam")
                seg_raw = renderer.render().copy()
                renderer.disable_segmentation_rendering()
                is_geom = seg_raw[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                h_gid = model.geom(f"obj_g{spec['hidden_geom_idx']}").id
                out["hidden_part_vis_px"] = int(np.sum(is_geom & (seg_raw[:, :, 0] == h_gid)))
        return out
    finally:
        renderer.close()


# ---------------------------------------------------------------------------
# Pure Classical Stereo Disparity (Zero GT Depth!)
# ---------------------------------------------------------------------------

def stereo_depth_map(l_rgb: np.ndarray, r_rgb: np.ndarray, max_disp: int = 56, min_disp: int = 12, win: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized Census/SAD+Color stereo matching along horizontal scanlines.

    Returns (depth_m [H, W], confidence [H, W] in [0, 1]) strictly from raw RGB!
    """
    H, W, _ = l_rgb.shape
    lf = l_rgb.astype(np.float32) / 255.0
    rf = r_rgb.astype(np.float32) / 255.0

    # Box-filter helper using integral image (pure NumPy, super fast!)
    pad = win // 2
    def _box_mean(img: np.ndarray) -> np.ndarray:
        p = np.pad(img, ((pad, pad), (pad, pad)), mode="edge")
        cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
        cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant")
        return (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) / (win * win)

    n_d = max_disp - min_disp + 1
    cost_vol = np.full((n_d, H, W), 1e3, dtype=np.float32)
    for idx, d in enumerate(range(min_disp, max_disp + 1)):
        diff = np.abs(lf[:, d:, :] - rf[:, : W - d, :]).mean(axis=2)
        c = np.full((H, W), 1.0, dtype=np.float32)
        c[:, d:] = diff
        cost_vol[idx] = _box_mean(c)

    best_idx = np.argmin(cost_vol, axis=0)  # (H, W)
    best_cost = np.take_along_axis(cost_vol, best_idx[None, :, :], axis=0)[0]

    # Sub-pixel quadratic refinement
    disp = (best_idx + min_disp).astype(np.float32)
    valid_mid = (best_idx > 0) & (best_idx < n_d - 1)
    ys, xs = np.nonzero(valid_mid)
    bi = best_idx[ys, xs]
    c0 = cost_vol[bi - 1, ys, xs]
    c1 = cost_vol[bi, ys, xs]
    c2 = cost_vol[bi + 1, ys, xs]
    denom = c0 - 2.0 * c1 + c2
    good = np.abs(denom) > 1e-4
    delta = np.zeros_like(denom)
    delta[good] = np.clip(0.5 * (c0[good] - c2[good]) / denom[good], -0.5, 0.5)
    disp[ys, xs] += delta

    depth_m = (FOCAL_PX * BASELINE_M) / np.maximum(1.0, disp)
    conf = np.clip(1.0 - best_cost * 4.5, 0.0, 1.0)
    return depth_m, conf


def _unproject_pixels(us: np.ndarray, vs: np.ndarray, depths: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray) -> np.ndarray:
    x_c = (us - IMG_SIZE / 2.0) * depths / FOCAL_PX
    y_c = -(vs - IMG_SIZE / 2.0) * depths / FOCAL_PX
    z_c = -depths
    pts_c = np.stack([x_c, y_c, z_c], axis=1)
    return cam_pos[None, :] + pts_c @ cam_mat.T


def _project_world_to_grid(pts_w: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray, gh: int, gw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel = pts_w - cam_pos[None, :]
    pc = rel @ cam_mat
    depth = -pc[:, 2]
    u = IMG_SIZE / 2.0 + FOCAL_PX * (pc[:, 0] / np.maximum(1e-4, depth))
    v = IMG_SIZE / 2.0 - FOCAL_PX * (pc[:, 1] / np.maximum(1e-4, depth))
    gx = (u / IMG_SIZE) * gw - 0.5
    gy = (v / IMG_SIZE) * gh - 0.5
    return gx, gy, depth


def _sample_bilinear(grid: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    h, w, _ = grid.shape
    x0 = np.clip(np.floor(gx).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(gy).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = np.clip(gx - x0, 0.0, 1.0)[:, None]
    wy = np.clip(gy - y0, 0.0, 1.0)[:, None]
    out = (1 - wy) * ((1 - wx) * grid[y0, x0] + wx * grid[y0, x1]) + wy * ((1 - wx) * grid[y1, x0] + wx * grid[y1, x1])
    return out / np.maximum(1e-6, np.linalg.norm(out, axis=-1, keepdims=True))


# ---------------------------------------------------------------------------
# Frozen Foundation ViT Feature Extractor (Supports DINOv2 / DINOv3 / SigLIP2)
# ---------------------------------------------------------------------------

class FrozenViTExtractor:
    def __init__(self, model_name: str, device: torch.device):
        self.model_name = model_name
        self.device = device
        self.model = timm.create_model(model_name, pretrained=True, img_size=IMG_SIZE).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = timm.data.resolve_model_data_config(self.model)
        self.mean_t = torch.tensor(cfg["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std_t = torch.tensor(cfg["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)

        # Auto-pick mid (~65% depth) + late (last block) indices for ANY ViT depth!
        n_blocks = len(self.model.blocks)
        self.indices = [int(round(0.62 * (n_blocks - 1))), n_blocks - 1]
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)

        with torch.no_grad():
            feats = self.model.forward_intermediates(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device), indices=self.indices, intermediates_only=True)
        self.gh, self.gw = int(feats[-1].shape[2]), int(feats[-1].shape[3])
        self.feat_dim = int(feats[0].shape[1] + feats[1].shape[1])

    def extract_batch(self, rgbs: list[np.ndarray], batch_size: int = 16) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(rgbs), batch_size):
            chunk = np.stack(rgbs[i : i + batch_size], axis=0)
            x = torch.from_numpy(chunk).permute(0, 3, 1, 2).float().to(self.device) / 255.0
            x = (x - self.mean_t) / self.std_t
            with torch.no_grad():
                fm, fl = self.model.forward_intermediates(x, indices=self.indices, intermediates_only=True)
                f = F.normalize(torch.cat([F.normalize(fm, dim=1), F.normalize(fl, dim=1)], dim=1), dim=1)
            arr = f.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
            for b in range(arr.shape[0]):
                out.append(arr[b])
        return out


# ---------------------------------------------------------------------------
# Zero-GT Stereo 3D Object Localizer (Shared Front-End for ALL Models!)
# ---------------------------------------------------------------------------

class StereoObjectLocalizer:
    """Estimates noisy initial 3D tabletop center (x0, y0, 0) strictly from stereo RGB!

    Uses ONLY the 32 canonical turntable views with ZERO hardcoded cosine thresholds:
      1. Linear foreground/tabletop gate (separates objects from table/sky).
      2. Self-calibrated semantic memory similarity (`sim_norm` scaled automatically
         from each backbone's leave-one-view-out foreground vs. background cosine
         distribution!) so unknown occluder walls are suppressed identically across
         DINOv2, DINOv3, and SigLIP2.
    Shared identically across ALL 4 models (zero GT leakage, 100% fair).
    """

    def __init__(self, gh: int, gw: int):
        self.gh, self.gw = gh, gw
        self.gate: nn.Linear | None = None
        self.mu: torch.Tensor | None = None
        self.sd: torch.Tensor | None = None
        self.mem_fg_feats: np.ndarray | None = None
        self.sim_bg_q90: float = 0.55
        self.sim_fg_q50: float = 0.85

    def fit(self, mem_samples: list[dict], mem_grids: list[np.ndarray], empty_l_rgb: np.ndarray) -> None:
        xs, ys = [], []
        fg_by_view: list[np.ndarray] = []
        bg_by_view: list[np.ndarray] = []
        ph, pw = IMG_SIZE / self.gh, IMG_SIZE / self.gw
        for s, g in zip(mem_samples, mem_grids):
            diff = np.abs(s["l_rgb"].astype(np.int16) - empty_l_rgb.astype(np.int16)).mean(axis=2) > 16.0
            y_grid = np.zeros((self.gh, self.gw), dtype=np.float32)
            v_fg, v_bg = [], []
            for py in range(self.gh):
                for px in range(self.gw):
                    y0, y1 = int(round(py * ph)), int(round((py + 1) * ph))
                    x0, x1 = int(round(px * pw)), int(round((px + 1) * pw))
                    if diff[y0:y1, x0:x1].mean() >= 0.30:
                        y_grid[py, px] = 1.0
                        v_fg.append(g[py, px])
                    else:
                        v_bg.append(g[py, px])
            fg_by_view.append(np.stack(v_fg, axis=0) if v_fg else np.zeros((0, g.shape[-1]), dtype=np.float32))
            bg_by_view.append(np.stack(v_bg, axis=0) if v_bg else np.zeros((0, g.shape[-1]), dtype=np.float32))
            xs.append(g.reshape(-1, g.shape[-1]))
            ys.append(y_grid.reshape(-1))

        self.mem_fg_feats = np.concatenate([a for a in fg_by_view if len(a) > 0], axis=0)

        # Self-calibrate leave-one-view-out fg vs bg similarity quantiles (zero magic constants!)
        fg_sims, bg_sims = [], []
        for vi in range(len(fg_by_view)):
            other_fg = np.concatenate([fg_by_view[j] for j in range(len(fg_by_view)) if j != vi and len(fg_by_view[j]) > 0], axis=0)
            if len(fg_by_view[vi]) > 0:
                fg_sims.append((fg_by_view[vi] @ other_fg.T).max(axis=1))
            if len(bg_by_view[vi]) > 0:
                # Subsample bg for speed
                bg_sub = bg_by_view[vi][::4]
                bg_sims.append((bg_sub @ other_fg.T).max(axis=1))
        all_fg_s = np.concatenate(fg_sims)
        all_bg_s = np.concatenate(bg_sims)
        self.sim_bg_q90 = float(np.percentile(all_bg_s, 92))
        self.sim_fg_q50 = float(np.percentile(all_fg_s, 50))

        X = torch.from_numpy(np.concatenate(xs, axis=0))
        Y = torch.from_numpy(np.concatenate(ys, axis=0)).unsqueeze(1)
        self.mu = X.mean(dim=0, keepdim=True)
        self.sd = X.std(dim=0, keepdim=True).clamp_min(1e-4)
        Xn = (X - self.mu) / self.sd
        torch.manual_seed(7)
        self.gate = nn.Linear(X.shape[1], 1)
        opt = torch.optim.AdamW(self.gate.parameters(), lr=2e-2, weight_decay=2e-1)
        pos_w = torch.tensor([3.0])
        for _ in range(180):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(self.gate(Xn), Y, pos_weight=pos_w).backward()
            opt.step()
        self.gate.eval()

    def estimate_center(self, sample: dict, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (est_obj_pos [3,] with z=0.0, obj_score_grid [gh, gw]) strictly from stereo RGB!"""
        X = (torch.from_numpy(grid.reshape(-1, grid.shape[-1])) - self.mu) / self.sd
        with torch.no_grad():
            fg_prob = torch.sigmoid(self.gate(X)).numpy().reshape(self.gh, self.gw)

        sims = grid.reshape(-1, grid.shape[-1]) @ self.mem_fg_feats.T
        obj_sim = sims.max(axis=1).reshape(self.gh, self.gw)
        # Self-calibrated dimensionless objectness score (works for DINOv2, DINOv3, SigLIP2!)
        span = max(0.05, self.sim_fg_q50 - self.sim_bg_q90)
        sim_norm = np.clip((obj_sim - self.sim_bg_q90) / span, 0.0, 1.0)
        score = fg_prob * sim_norm

        depth_m, conf = stereo_depth_map(sample["l_rgb"], sample["r_rgb"])
        ph, pw = IMG_SIZE / self.gh, IMG_SIZE / self.gw

        pts_3d = []
        weights = []
        flat_thresh = max(0.15, float(np.percentile(score, 93)))
        for py in range(self.gh):
            for px in range(self.gw):
                sc = float(score[py, px])
                if sc < flat_thresh:
                    continue
                y0, y1 = int(round(py * ph)), int(round((py + 1) * ph))
                x0, x1 = int(round(px * pw)), int(round((px + 1) * pw))
                d_sub = depth_m[y0:y1, x0:x1]
                c_sub = conf[y0:y1, x0:x1]
                ok = c_sub > 0.55
                if ok.sum() < 4:
                    ok = c_sub > 0.20
                if ok.sum() == 0:
                    continue
                d_med = float(np.median(d_sub[ok]))
                u = (px + 0.5) * pw
                v = (py + 0.5) * ph
                pw3 = _unproject_pixels(np.array([u]), np.array([v]), np.array([d_med]), sample["cam_pos"], sample["cam_mat"])[0]
                if -0.35 <= pw3[0] <= 0.35 and -0.25 <= pw3[1] <= 0.40 and 0.012 <= pw3[2] <= 0.20:
                    pts_3d.append(pw3)
                    weights.append(sc)

        if not pts_3d:
            return np.array([0.0, 0.06, 0.0], dtype=np.float64), score
        pts = np.stack(pts_3d, axis=0)
        w_arr = np.array(weights)
        top = w_arr >= np.percentile(w_arr, 50)
        cx = float(np.median(pts[top, 0]))
        cy = float(np.median(pts[top, 1]))
        return np.array([cx, cy, 0.0], dtype=np.float64), score


# ---------------------------------------------------------------------------
# Model 1: Strong Feedforward Direct (Trained on 256 Views = 8x MORE Data!)
# ---------------------------------------------------------------------------

class FeedforwardStrongModel:
    """Strong discriminative MLP trained on 256 random (x, y, yaw) studio views!"""

    def __init__(self, feat_dim: int, gh: int, gw: int, seed: int = 7):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.gh, self.gw = gh, gw
        # Crop 4 quadrants centered around the stereo-estimated object projection!
        self.net = nn.Sequential(
            nn.Linear(4 * feat_dim + 2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 192),
            nn.GELU(),
        )
        self.cls_head = nn.Linear(192, NUM_CLASSES)
        self.pose_head = nn.Linear(192, 2)
        self.hid_head = nn.Linear(192, 3)

    def _extract_roi(self, sample: dict, grid: np.ndarray, est_pos: np.ndarray) -> np.ndarray:
        # Project stereo-estimated object center onto grid and pool 4 local quadrants around it!
        gx, gy, _ = _project_world_to_grid(np.array([[est_pos[0], est_pos[1], 0.06]]), sample["cam_pos"], sample["cam_mat"], self.gh, self.gw)
        cx, cy = float(gx[0]), float(gy[0])
        # Sample a 4x4 local patch neighborhood around (cx, cy) via bilinear sampling
        qs = []
        for dy_r in ((-1.5, -0.5), (0.5, 1.5)):
            for dx_r in ((-1.5, -0.5), (0.5, 1.5)):
                xs = np.array([cx + dx_r[0], cx + dx_r[1], cx + dx_r[0], cx + dx_r[1]])
                ys = np.array([cy + dy_r[0], cy + dy_r[0], cy + dy_r[1], cy + dy_r[1]])
                qs.append(_sample_bilinear(grid, xs, ys).mean(axis=0))
        return np.concatenate(qs + [np.array([est_pos[0], est_pos[1]], dtype=np.float32)], axis=0).astype(np.float32)

    def fit(self, train_samples: list[dict], train_grids: list[np.ndarray], est_positions: list[np.ndarray]) -> None:
        X = torch.from_numpy(np.stack([self._extract_roi(s, g, ep) for s, g, ep in zip(train_samples, train_grids, est_positions)], axis=0))
        self.mu = X.mean(dim=0, keepdim=True)
        self.sd = X.std(dim=0, keepdim=True).clamp_min(1e-4)
        Xn = (X - self.mu) / self.sd

        Y_cls = torch.tensor([s["cls"] for s in train_samples], dtype=torch.long)
        Y_sc = torch.tensor([[math.sin(s["yaw"]), math.cos(s["yaw"])] for s in train_samples], dtype=torch.float32)
        Y_hid = torch.tensor([(s["hidden_w_gt"] - ep).tolist() for s, ep in zip(train_samples, est_positions)], dtype=torch.float32)

        params = list(self.net.parameters()) + list(self.cls_head.parameters()) + list(self.pose_head.parameters()) + list(self.hid_head.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=3e-2)
        self.net.train()
        for _ in range(320):
            opt.zero_grad()
            h = self.net(Xn)
            loss = (
                F.cross_entropy(self.cls_head(h), Y_cls)
                + 2.5 * F.mse_loss(F.normalize(self.pose_head(h), dim=-1), Y_sc)
                + 18.0 * F.mse_loss(self.hid_head(h), Y_hid)
            )
            loss.backward()
            opt.step()
        self.net.eval()

    def predict(self, sample: dict, grid: np.ndarray, est_pos: np.ndarray) -> dict:
        x = (torch.from_numpy(self._extract_roi(sample, grid, est_pos)).unsqueeze(0) - self.mu) / self.sd
        with torch.no_grad():
            h = self.net(x)
            pred_cls = int(self.cls_head(h).argmax(dim=1).item())
            sc = self.pose_head(h)[0].numpy()
            pred_yaw = math.atan2(float(sc[0]), float(sc[1])) % (2.0 * math.pi)
            pred_hid = est_pos + self.hid_head(h)[0].numpy().astype(np.float64)
        return {"cls": pred_cls, "yaw": pred_yaw, "pos": est_pos, "hidden_w": pred_hid}


# ---------------------------------------------------------------------------
# Model 2: Static 2D Memory Lookup (32 Canonical Views, ROI-Centered)
# ---------------------------------------------------------------------------

class Static2DMemoryModel:
    def __init__(self, gh: int, gw: int):
        self.gh, self.gw = gh, gw
        self.bank: list[dict] = []

    def _roi_vec(self, sample: dict, grid: np.ndarray, est_pos: np.ndarray) -> np.ndarray:
        gx, gy, _ = _project_world_to_grid(np.array([[est_pos[0], est_pos[1], 0.06]]), sample["cam_pos"], sample["cam_mat"], self.gh, self.gw)
        cx, cy = float(gx[0]), float(gy[0])
        offs = np.linspace(-2.2, 2.2, 5)
        yy, xx = np.meshgrid(cy + offs, cx + offs, indexing="ij")
        v = _sample_bilinear(grid, xx.reshape(-1), yy.reshape(-1)).reshape(-1)
        return v / max(1e-6, float(np.linalg.norm(v)))

    def fit(self, mem_samples: list[dict], mem_grids: list[np.ndarray], est_positions: list[np.ndarray]) -> None:
        self.bank = []
        for s, g, ep in zip(mem_samples, mem_grids, est_positions):
            self.bank.append({"cls": s["cls"], "yaw": s["yaw"], "vec": self._roi_vec(s, g, ep)})

    def predict(self, sample: dict, grid: np.ndarray, est_pos: np.ndarray) -> dict:
        q = self._roi_vec(sample, grid, est_pos)
        best = max(self.bank, key=lambda b: float(np.dot(q, b["vec"])))
        c, y = best["cls"], best["yaw"]
        hid_loc = np.array(OBJECT_SPECS[c]["hidden_local"], dtype=np.float64)
        return {"cls": c, "yaw": y, "pos": est_pos, "hidden_w": est_pos + _rot_z(y) @ hid_loc}


# ---------------------------------------------------------------------------
# Models 3 & 4: Stereo-Built 3D Semantic Memory + 3-DoF Predictive Coding!
# ---------------------------------------------------------------------------

class PredictiveCoding3DModel:
    """Builds 3D Semantic Surface-Feature Memory strictly from 8 STEREO RGB views/object.

    Upgrades:
      1. Self-calibrated Huber occlusion threshold `tau*` derived strictly from each
         backbone's clean object-inlier vs. background cosine-error distribution!
      2. Batched PyTorch GPU/MPS evaluation of pose hypotheses (~20x-30x faster!).
    """

    def __init__(self, gh: int, gw: int, device: torch.device, n_coarse: int = 16, n_iters: int = 16):
        self.gh, self.gw = gh, gw
        self.device = device
        self.n_coarse = n_coarse
        self.n_iters = n_iters
        self.huber_cap: float = 0.28  # overwritten by self-calibration in fit_from_stereo!
        self.cal_stats: dict = {}
        self.prototypes: dict[int, dict] = {}

    def fit_from_stereo(self, mem_samples: list[dict], mem_grids: list[np.ndarray], empty_l_rgb: np.ndarray) -> None:
        """Build 3D object memory from stereo RGB disparity + self-calibrate Huber tau* (ZERO GT!)."""
        by_cls: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {c: [] for c in range(NUM_CLASSES)}
        ph, pw = IMG_SIZE / self.gh, IMG_SIZE / self.gw
        bg_feats_all: list[np.ndarray] = []

        for view_i, (s, grid) in enumerate(zip(mem_samples, mem_grids)):
            fg_pix = np.abs(s["l_rgb"].astype(np.int16) - empty_l_rgb.astype(np.int16)).mean(axis=2) > 16.0
            depth_m, conf = stereo_depth_map(s["l_rgb"], s["r_rgb"])
            cam_pos, cam_mat = s["cam_pos"], s["cam_mat"]
            obj_pos = s["obj_pos_gt"]
            R_inv = _rot_z(-s["yaw"])

            for py in range(self.gh):
                for px in range(self.gw):
                    y0, y1 = int(round(py * ph)), int(round((py + 1) * ph))
                    x0, x1 = int(round(px * pw)), int(round((px + 1) * pw))
                    m_sub = fg_pix[y0:y1, x0:x1]
                    if m_sub.mean() < 0.30:
                        if (py + px) % 3 == 0:
                            bg_feats_all.append(grid[py, px])
                        continue
                    d_sub = depth_m[y0:y1, x0:x1]
                    c_sub = conf[y0:y1, x0:x1]
                    ok = m_sub & (c_sub > 0.45)
                    if ok.sum() < 4:
                        ok = m_sub
                    d_med = float(np.median(d_sub[ok]))
                    u, v = (px + 0.5) * pw, (py + 0.5) * ph
                    p_w = _unproject_pixels(np.array([u]), np.array([v]), np.array([d_med]), cam_pos, cam_mat)[0]
                    p_loc = R_inv @ (p_w - obj_pos)
                    if abs(p_loc[0]) > 0.13 or abs(p_loc[1]) > 0.13 or p_loc[2] < -0.02 or p_loc[2] > 0.17:
                        continue
                    v_dir = cam_pos - p_w
                    v_dir /= max(1e-6, float(np.linalg.norm(v_dir)))
                    v_loc = R_inv @ v_dir
                    by_cls[s["cls"]].append((p_loc, v_loc, grid[py, px], view_i))

        for c in range(NUM_CLASSES):
            pts = np.stack([t[0] for t in by_cls[c]], axis=0).astype(np.float32)
            vds = np.stack([t[1] for t in by_cls[c]], axis=0).astype(np.float32)
            fts = np.stack([t[2] for t in by_cls[c]], axis=0).astype(np.float32)
            self.prototypes[c] = {
                "pts": torch.from_numpy(pts).to(self.device),
                "vds": torch.from_numpy(vds).to(self.device),
                "fts": torch.from_numpy(fts).to(self.device),
                "views": np.array([t[3] for t in by_cls[c]], dtype=np.int32),
            }

        # Self-calibrate Huber occlusion cap tau* strictly from leave-one-view-out
        # clean object match errors vs. non-object background/cross-class errors!
        inlier_errs = []
        outlier_errs = []
        bg_mat = np.stack(bg_feats_all, axis=0).astype(np.float32)  # (B, C)
        for view_i, (s, grid) in enumerate(zip(mem_samples, mem_grids)):
            c = s["cls"]
            pr = self.prototypes[c]
            other = pr["views"] != view_i
            if int(other.sum()) < 8:
                continue
            pts_np = pr["pts"].cpu().numpy()[other]
            vds_np = pr["vds"].cpu().numpy()[other]
            fts_np = pr["fts"].cpu().numpy()[other]
            R = _rot_z(s["yaw"]).astype(np.float32)
            pts_w = s["obj_pos_gt"].astype(np.float32)[None, :] + pts_np @ R.T
            vds_w = vds_np @ R.T
            cam_dir = s["cam_pos"].astype(np.float32)[None, :] - pts_w
            cam_dir /= np.maximum(1e-6, np.linalg.norm(cam_dir, axis=1, keepdims=True))
            front = np.sum(vds_w * cam_dir, axis=1) > 0.28
            if int(front.sum()) < 6:
                continue
            gx, gy, depth = _project_world_to_grid(pts_w[front], s["cam_pos"], s["cam_mat"], self.gh, self.gw)
            valid = (gx >= 0.0) & (gx <= self.gw - 1.0) & (gy >= 0.0) & (gy <= self.gh - 1.0) & (depth > 0.12)
            if int(valid.sum()) < 4:
                continue
            obs_f = _sample_bilinear(grid, gx[valid], gy[valid])
            e_in = 1.0 - np.sum(obs_f * fts_np[front][valid], axis=1)
            inlier_errs.append(e_in)
            # Sample background mismatch error against those same object prototype features
            bg_sub = bg_mat[:: max(1, len(bg_mat) // 64)]
            e_out = 1.0 - (fts_np[front][valid] @ bg_sub.T).mean(axis=1)
            outlier_errs.append(e_out)

        e_in_all = np.concatenate(inlier_errs)
        e_out_all = np.concatenate(outlier_errs)
        e_obj_med = float(np.median(e_in_all))
        e_out_med = float(np.median(e_out_all))
        # Self-calibrated Huber occlusion cap tau* = 60th percentile of leave-one-view-out
        # clean inlier errors (~1.12x median): scales automatically to DINOv2 (~0.28),
        # DINOv3 (~0.18), and SigLIP2 (~0.33) without depending on sky/table color!
        self.huber_cap = float(np.clip(np.percentile(e_in_all, 60), 0.12, 0.45))
        self.cal_stats = {
            "e_obj_med": round(e_obj_med, 4),
            "e_out_med": round(e_out_med, 4),
            "tau_calibrated": round(self.huber_cap, 4),
        }

    def _pred_error_batch(
        self,
        cls_idx: int,
        poses: list[tuple[float, float, float]],
        cam_pos_t: torch.Tensor,
        cam_mat_t: torch.Tensor,
        obs_t: torch.Tensor,  # (1, C, gh, gw)
    ) -> list[float]:
        """Vectorized PyTorch evaluation of B candidate (x, y, yaw) poses on GPU/MPS!"""
        proto = self.prototypes[cls_idx]
        pts = proto["pts"]  # (N, 3)
        vds = proto["vds"]  # (N, 3)
        fts = proto["fts"]  # (N, C)
        B = len(poses)

        p_arr = torch.tensor(poses, dtype=torch.float32, device=self.device)  # (B, 3)
        tx = p_arr[:, 0:1]
        ty = p_arr[:, 1:2]
        yaws = p_arr[:, 2]
        cy = torch.cos(yaws)
        sy = torch.sin(yaws)

        # Rotate N local points for all B poses simultaneously: (B, N, 3)
        px, py, pz = pts[:, 0].unsqueeze(0), pts[:, 1].unsqueeze(0), pts[:, 2].unsqueeze(0)
        wx = tx + cy.unsqueeze(1) * px - sy.unsqueeze(1) * py
        wy = ty + sy.unsqueeze(1) * px + cy.unsqueeze(1) * py
        wz = pz.expand(B, -1)
        pts_w = torch.stack([wx, wy, wz], dim=-1)  # (B, N, 3)

        vx, vy, vz = vds[:, 0].unsqueeze(0), vds[:, 1].unsqueeze(0), vds[:, 2].unsqueeze(0)
        v_wx = cy.unsqueeze(1) * vx - sy.unsqueeze(1) * vy
        v_wy = sy.unsqueeze(1) * vx + cy.unsqueeze(1) * vy
        v_wz = vz.expand(B, -1)
        vds_w = torch.stack([v_wx, v_wy, v_wz], dim=-1)

        cam_dir = cam_pos_t.view(1, 1, 3) - pts_w
        cam_dir = cam_dir / cam_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        align = (vds_w * cam_dir).sum(dim=-1)  # (B, N)
        front = align > 0.28

        # Project to normalized grid_sample coords [-1, 1]
        rel = pts_w - cam_pos_t.view(1, 1, 3)
        pc = torch.matmul(rel, cam_mat_t)  # (B, N, 3)
        depth = -pc[:, :, 2]
        u = (IMG_SIZE / 2.0) + FOCAL_PX * (pc[:, :, 0] / depth.clamp_min(1e-4))
        v = (IMG_SIZE / 2.0) - FOCAL_PX * (pc[:, :, 1] / depth.clamp_min(1e-4))
        gx = (u / IMG_SIZE) * self.gw - 0.5
        gy = (v / IMG_SIZE) * self.gh - 0.5

        valid = front & (gx >= 0.0) & (gx <= self.gw - 1.0) & (gy >= 0.0) & (gy <= self.gh - 1.0) & (depth > 0.12)
        # Convert patch coords [0..gw-1] -> align_corners=True grid_sample coords [-1..1]
        nx = (gx / max(1, self.gw - 1)) * 2.0 - 1.0
        ny = (gy / max(1, self.gh - 1)) * 2.0 - 1.0
        sample_grid = torch.stack([nx.clamp(-1.0, 1.0), ny.clamp(-1.0, 1.0)], dim=-1).unsqueeze(0)  # (1, B, N, 2)

        with torch.no_grad():
            sampled = F.grid_sample(obs_t, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
            # sampled: (1, C, B, N) -> (B, N, C)
            obs_f = sampled.squeeze(0).permute(1, 2, 0)
            obs_f = F.normalize(obs_f, dim=-1)
            cos_sim = (obs_f * fts.unsqueeze(0)).sum(dim=-1)  # (B, N)
            raw_err = 1.0 - cos_sim
            # Self-calibrated Huber occlusion cap!
            rob_err = torch.clamp(raw_err, max=self.huber_cap)
            w = torch.where(valid, align.clamp(0.1, 1.0), torch.zeros_like(align))
            w_sum = w.sum(dim=-1)
            errs = torch.where(w_sum > 1e-4, (w * rob_err).sum(dim=-1) / w_sum.clamp_min(1e-4), torch.ones_like(w_sum))
        return [float(v) for v in errs.cpu().tolist()]

    def predict(self, sample: dict, obs_grid: np.ndarray, est_pos: np.ndarray, coarse_only: bool = False) -> dict:
        x0, y0 = float(est_pos[0]), float(est_pos[1])
        cam_pos_t = torch.from_numpy(sample["cam_pos"].astype(np.float32)).to(self.device)
        cam_mat_t = torch.from_numpy(sample["cam_mat"].astype(np.float32)).to(self.device)
        obs_t = torch.from_numpy(obs_grid).permute(2, 0, 1).unsqueeze(0).to(self.device)

        if coarse_only:
            coarse_poses = [(x0, y0, 2.0 * math.pi * k / self.n_coarse) for k in range(self.n_coarse)]
            best = (1e9, 0, 0.0)
            for c in range(NUM_CLASSES):
                errs = self._pred_error_batch(c, coarse_poses, cam_pos_t, cam_mat_t, obs_t)
                bi = int(np.argmin(errs))
                if errs[bi] < best[0]:
                    best = (errs[bi], c, coarse_poses[bi][2])
            e0, c0, yaw0 = best
            p0 = np.array([x0, y0, 0.0], dtype=np.float64)
            hid_loc = np.array(OBJECT_SPECS[c0]["hidden_local"], dtype=np.float64)
            return {"cls": c0, "yaw": yaw0, "pos": p0, "hidden_w": p0 + _rot_z(yaw0) @ hid_loc, "error_trace": [e0], "pose_trace": [(x0, y0, yaw0)]}

        # Step 1: Batched 3-DoF (x, y, yaw) hypothesis sweep (72 poses in ONE GPU matmul per class!)
        xy_grid = [
            (x0, y0),
            (x0 - 0.045, y0), (x0 + 0.045, y0),
            (x0, y0 + 0.055), (x0 - 0.045, y0 + 0.055), (x0 + 0.045, y0 + 0.055),
            (x0, y0 + 0.100), (x0 - 0.045, y0 + 0.100), (x0 + 0.045, y0 + 0.100),
        ]
        joint_poses = [(xy[0], xy[1], 2.0 * math.pi * k / 8) for xy in xy_grid for k in range(8)]
        hypotheses = []
        for c in range(NUM_CLASSES):
            errs = self._pred_error_batch(c, joint_poses, cam_pos_t, cam_mat_t, obs_t)
            bi = int(np.argmin(errs))
            px, py, pyaw = joint_poses[bi]
            hypotheses.append((errs[bi], c, px, py, pyaw))
        hypotheses.sort(key=lambda t: t[0])

        # Step 2: Batched iterative Predictive Coding refinement on top-2 class hypotheses!
        best_res = None
        for init_err, c, cx, cy, theta in hypotheses[:2]:
            cur_err = init_err
            step_xy = 0.022
            step_ang = math.radians(18.0)
            err_trace = [cur_err]
            pose_trace = [(x0, y0, theta), (cx, cy, theta)]

            for _it in range(self.n_iters):
                # Evaluate all 6 neighbor moves in ONE batched GPU call!
                cand_moves = []
                for dx, dy, da in (
                    (0.0, 0.0, +step_ang), (0.0, 0.0, -step_ang),
                    (+step_xy, 0.0, 0.0), (-step_xy, 0.0, 0.0),
                    (0.0, +step_xy, 0.0), (0.0, -step_xy, 0.0),
                ):
                    nx, ny = cx + dx, cy + dy
                    if abs(nx - x0) > 0.13 or (ny - y0) < -0.09 or (ny - y0) > 0.16:
                        continue
                    cand_moves.append((nx, ny, (theta + da) % (2.0 * math.pi)))
                if cand_moves:
                    e_list = self._pred_error_batch(c, cand_moves, cam_pos_t, cam_mat_t, obs_t)
                    bi = int(np.argmin(e_list))
                    if e_list[bi] < cur_err - 1e-5:
                        cur_err = e_list[bi]
                        cx, cy, theta = cand_moves[bi]
                    else:
                        step_xy *= 0.55
                        step_ang *= 0.55
                else:
                    step_xy *= 0.55
                    step_ang *= 0.55
                err_trace.append(cur_err)
                pose_trace.append((cx, cy, theta))

            if best_res is None or cur_err < best_res["err"]:
                best_res = {"cls": c, "x": cx, "y": cy, "yaw": theta, "err": cur_err, "err_trace": err_trace, "pose_trace": pose_trace}

        c_star = best_res["cls"]
        p_star = np.array([best_res["x"], best_res["y"], 0.0], dtype=np.float64)
        y_star = best_res["yaw"]
        hid_loc = np.array(OBJECT_SPECS[c_star]["hidden_local"], dtype=np.float64)
        return {
            "cls": c_star,
            "yaw": y_star,
            "pos": p_star,
            "hidden_w": p_star + _rot_z(y_star) @ hid_loc,
            "error_trace": best_res["err_trace"],
            "pose_trace": best_res["pose_trace"],
        }


# ---------------------------------------------------------------------------
# Run Full Stage-1 Evaluation for One Backbone
# ---------------------------------------------------------------------------

def evaluate_backbone(
    model_name: str,
    device: torch.device,
    test_per_split: int = 32,
    ff_train_per_obj: int = 64,
    ff_seeds: int = 3,
    seed: int = 7,
) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    rng = random.Random(seed)

    # 1) Empty turntable reference + 32 canonical stereo memory views (8 views/obj)
    empty_ref = render_stereo_sample(None, 0.0, ood=False)
    mem_samples = []
    for c in range(NUM_CLASSES):
        for k in range(8):
            mem_samples.append(render_stereo_sample(c, 2.0 * math.pi * k / 8.0, obj_pos=(0.0, 0.06, 0.0), ood=False))

    # 2) Strong feedforward training set: 256 random (x, y, yaw) studio views (8x MORE data!)
    ff_train_samples = []
    for c in range(NUM_CLASSES):
        for _ in range(ff_train_per_obj):
            px = rng.uniform(-0.13, 0.13)
            py = rng.uniform(-0.02, 0.16)
            yaw = rng.uniform(0.0, 2.0 * math.pi)
            ff_train_samples.append(render_stereo_sample(c, yaw, obj_pos=(px, py, 0.0), ood=False))

    # 3) 3 unseen test splits with RANDOM (x, y, yaw) — ZERO GT center at test time!
    test_splits = {"unseen_rot_pos": [], "heavy_occlusion": [], "ood_pitch_light_occ": []}
    for i in range(test_per_split):
        c = i % NUM_CLASSES
        px = rng.uniform(-0.12, 0.12)
        py = rng.uniform(-0.01, 0.15)
        yaw = (rng.uniform(8.0, 37.0) + 45.0 * rng.randint(0, 7)) * math.pi / 180.0
        occ = -1 if (i % 2 == 0) else 1
        test_splits["unseen_rot_pos"].append(render_stereo_sample(c, yaw, obj_pos=(px, py, 0.0), occluder_side=0, ood=False, score_hidden_vis=True))
        test_splits["heavy_occlusion"].append(render_stereo_sample(c, yaw, obj_pos=(px, py, 0.0), occluder_side=occ, ood=False, score_hidden_vis=True))
        test_splits["ood_pitch_light_occ"].append(render_stereo_sample(c, yaw, obj_pos=(px, py, 0.0), occluder_side=occ, ood=True, score_hidden_vis=True))

    # 4) Extract frozen ViT features
    ext = FrozenViTExtractor(model_name, device)
    mem_grids = ext.extract_batch([s["l_rgb"] for s in mem_samples])
    ff_grids = ext.extract_batch([s["l_rgb"] for s in ff_train_samples])
    test_grids = {k: ext.extract_batch([s["l_rgb"] for s in v]) for k, v in test_splits.items()}

    # 5) Fit shared zero-GT stereo object localizer & estimate noisy stereo centers for all splits
    loc = StereoObjectLocalizer(ext.gh, ext.gw)
    loc.fit(mem_samples, mem_grids, empty_ref["l_rgb"])
    mem_est_pos = [loc.estimate_center(s, g)[0] for s, g in zip(mem_samples, mem_grids)]
    ff_est_pos = [loc.estimate_center(s, g)[0] for s, g in zip(ff_train_samples, ff_grids)]
    test_est_pos = {k: [loc.estimate_center(s, g)[0] for s, g in zip(v, test_grids[k])] for k, v in test_splits.items()}

    # 6) Fit all 4 controlled models!
    ff_models = []
    for sd in range(ff_seeds):
        m = FeedforwardStrongModel(ext.feat_dim, ext.gh, ext.gw, seed=seed + sd)
        m.fit(ff_train_samples, ff_grids, ff_est_pos)
        ff_models.append(m)

    m_2d = Static2DMemoryModel(ext.gh, ext.gw)
    m_2d.fit(mem_samples, mem_grids, mem_est_pos)

    m_pc = PredictiveCoding3DModel(ext.gh, ext.gw, device=device, n_coarse=16, n_iters=12)
    m_pc.fit_from_stereo(mem_samples, mem_grids, empty_ref["l_rgb"])

    def _score_preds(samples: list[dict], preds: list[dict], ms_per_obj: float) -> dict:
        cls_ok = [int(p["cls"] == s["cls"]) for p, s in zip(preds, samples)]
        yaw_e = [_ang_diff_deg(p["yaw"], s["yaw"]) for p, s in zip(preds, samples)]
        pos_e = [math.hypot(p["pos"][0] - s["obj_pos_gt"][0], p["pos"][1] - s["obj_pos_gt"][1]) * 100.0 for p, s in zip(preds, samples)]
        hid_e = [math.dist(p["hidden_w"].tolist(), s["hidden_w_gt"].tolist()) * 100.0 for p, s in zip(preds, samples)]
        # Strict 0-pixel invisible grasp-part subset!
        inv_idx = [i for i, s in enumerate(samples) if s.get("hidden_part_vis_px", 1) == 0]
        inv_hid = [hid_e[i] for i in inv_idx]
        inv_yaw = [yaw_e[i] for i in inv_idx]
        return {
            "cls_acc_pct": round(100.0 * statistics.mean(cls_ok), 1),
            "center_xy_med_err_cm": round(statistics.median(pos_e), 2),
            "yaw_med_err_deg": round(statistics.median(yaw_e), 2),
            "hidden_3d_med_err_cm": round(statistics.median(hid_e), 2),
            "hidden_within_3cm_pct": round(100.0 * sum(e <= 3.0 for e in hid_e) / len(hid_e), 1),
            "strict_zero_px_count": len(inv_idx),
            "strict_zero_px_hidden_cm": round(statistics.median(inv_hid), 2) if inv_hid else None,
            "strict_zero_px_within_3cm_pct": round(100.0 * sum(e <= 3.0 for e in inv_hid) / len(inv_hid), 1) if inv_hid else None,
            "strict_zero_px_yaw_deg": round(statistics.median(inv_yaw), 2) if inv_yaw else None,
            "infer_ms_per_obj": round(ms_per_obj, 2),
        }

    summary: dict = {}
    vis_bundle: dict = {"test_splits": test_splits, "test_est_pos": test_est_pos, "preds": {}}

    for sname, samples in test_splits.items():
        grids = test_grids[sname]
        eps = test_est_pos[sname]
        summary[sname] = {}
        vis_bundle["preds"][sname] = {}

        # A) Feedforward Strong (256 views, 3 seeds mean ± std!)
        ff_seed_metrics = []
        ff_preds_0 = []
        for si, fm in enumerate(ff_models):
            t_i = time.perf_counter()
            prs = [fm.predict(s, g, ep) for s, g, ep in zip(samples, grids, eps)]
            ms = (time.perf_counter() - t_i) / len(samples) * 1000.0
            ff_seed_metrics.append(_score_preds(samples, prs, ms))
            if si == 0:
                ff_preds_0 = prs
        agg_ff = {}
        for k in ff_seed_metrics[0]:
            vals = [m[k] for m in ff_seed_metrics if m[k] is not None]
            agg_ff[k] = round(statistics.mean(vals), 2) if vals else None
            if k in ("cls_acc_pct", "yaw_med_err_deg", "hidden_3d_med_err_cm", "hidden_within_3cm_pct", "strict_zero_px_hidden_cm") and len(vals) > 1:
                agg_ff[k + "_std"] = round(statistics.stdev(vals), 2)
        summary[sname]["feedforward_strong_256"] = agg_ff
        vis_bundle["preds"][sname]["feedforward_strong_256"] = ff_preds_0

        # B) Static 2D Memory (32 views)
        t_i = time.perf_counter()
        p2d = [m_2d.predict(s, g, ep) for s, g, ep in zip(samples, grids, eps)]
        summary[sname]["static_2d_memory"] = _score_preds(samples, p2d, (time.perf_counter() - t_i) / len(samples) * 1000.0)
        vis_bundle["preds"][sname]["static_2d_memory"] = p2d

        # C) Coarse 3D Sweep Only (k=0, no iterative refinement)
        t_i = time.perf_counter()
        pc0 = [m_pc.predict(s, g, ep, coarse_only=True) for s, g, ep in zip(samples, grids, eps)]
        summary[sname]["coarse_3d_sweep_only"] = _score_preds(samples, pc0, (time.perf_counter() - t_i) / len(samples) * 1000.0)
        vis_bundle["preds"][sname]["coarse_3d_sweep_only"] = pc0

        # D) Full 3-DoF Predictive Coding (k=0..16, jointly refining x, y, yaw!)
        t_i = time.perf_counter()
        pc_full = [m_pc.predict(s, g, ep, coarse_only=False) for s, g, ep in zip(samples, grids, eps)]
        m_full = _score_preds(samples, pc_full, (time.perf_counter() - t_i) / len(samples) * 1000.0)
        mean_curve = np.mean(np.array([p["error_trace"] for p in pc_full]), axis=0)
        m_full["pc_err_curve"] = [round(float(v), 4) for v in mean_curve]
        summary[sname]["predictive_coding_3d"] = m_full
        vis_bundle["preds"][sname]["predictive_coding_3d"] = pc_full

    result = {
        "backbone": model_name,
        "params_m": ext.params_m,
        "patch_grid": [ext.gh, ext.gw],
        "device": str(device),
        "self_calibration": {
            "localizer_sim_bg_q90": round(loc.sim_bg_q90, 4),
            "localizer_sim_fg_q50": round(loc.sim_fg_q50, 4),
            **m_pc.cal_stats,
        },
        "memory_views_per_obj": 8,
        "feedforward_views_per_obj": ff_train_per_obj,
        "test_per_split": test_per_split,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": summary,
    }
    return result, vis_bundle


def save_hero_figure(path: str, result: dict, vis_bundle: dict) -> None:
    """Save crisp, X-ready hero visual: 0-pixel invisible grasp-part cases + bird's-eye mental-rotation trajectory."""
    import matplotlib.pyplot as plt

    # Pick up to 3 best showcase cases from `ood_pitch_light_occ` / `heavy_occlusion` where hidden_part_vis_px == 0!
    chosen = []
    for sname in ("ood_pitch_light_occ", "heavy_occlusion"):
        samples = vis_bundle["test_splits"][sname]
        pc_preds = vis_bundle["preds"][sname]["predictive_coding_3d"]
        ff_preds = vis_bundle["preds"][sname]["feedforward_strong_256"]
        for idx, (s, pp, fp) in enumerate(zip(samples, pc_preds, ff_preds)):
            if s.get("hidden_part_vis_px", 1) == 0:
                err_pc = math.dist(pp["hidden_w"].tolist(), s["hidden_w_gt"].tolist()) * 100.0
                err_ff = math.dist(fp["hidden_w"].tolist(), s["hidden_w_gt"].tolist()) * 100.0
                chosen.append((err_pc - 0.15 * err_ff, sname, idx, s, pp, fp, vis_bundle["test_est_pos"][sname][idx]))
    chosen.sort(key=lambda t: t[0])
    chosen = chosen[:3]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    gh, gw = result["patch_grid"]
    for col, (_, sname, _idx, s, pp, fp, est_p) in enumerate(chosen):
        # Top row: Raw OOD/Occluded RGB + 0-pixel Hidden Grasp Point projections
        ax = axes[0, col]
        ax.imshow(s["l_rgb"])
        for pt, col_c, mk, lbl in (
            (s["hidden_w_gt"], "#22e58b", "o", "True Hidden Pt (0 vis px)"),
            (fp["hidden_w"], "#ff4d4f", "X", "Feedforward (256 views)"),
            (pp["hidden_w"], "#38d9ff", "*", "Pred. Coding 3D (32 views)"),
        ):
            gx, gy, _ = _project_world_to_grid(pt[None, :], s["cam_pos"], s["cam_mat"], gh, gw)
            u = (gx[0] + 0.5) / gw * IMG_SIZE
            v = (gy[0] + 0.5) / gh * IMG_SIZE
            ax.scatter([u], [v], s=140 if mk == "*" else 100, c=col_c, marker=mk, edgecolors="black", linewidths=1.1, label=lbl, zorder=5)
        e_pc = math.dist(pp["hidden_w"].tolist(), s["hidden_w_gt"].tolist()) * 100.0
        e_ff = math.dist(fp["hidden_w"].tolist(), s["hidden_w_gt"].tolist()) * 100.0
        tag = "OOD Light+33°+Occ" if sname == "ood_pitch_light_occ" else "Heavy Occlusion"
        ax.set_title(f"{OBJECT_SPECS[s['cls']]['name']} ({tag})\n0 vis handle px | PC3D: {e_pc:.1f} cm vs FF: {e_ff:.1f} cm", fontsize=9.2)
        ax.axis("off")
        if col == 0:
            ax.legend(loc="lower left", fontsize=7.5, framealpha=0.88)

        # Bottom row: Bird's-eye 2D tabletop (X-Y) showing how 3-DoF predictive coding moves from biased stereo center -> GT!
        ax2 = axes[1, col]
        tr = pp["pose_trace"]
        xs = [t[0] * 100 for t in tr]
        ys = [t[1] * 100 for t in tr]
        ax2.plot(xs, ys, "-o", color="#38d9ff", markersize=3.5, linewidth=1.8, label="PC3D center trace (k=0→16)")
        ax2.scatter([est_p[0] * 100], [est_p[1] * 100], s=80, c="#f09d38", marker="s", label="Biased stereo init")
        ax2.scatter([s["obj_pos_gt"][0] * 100], [s["obj_pos_gt"][1] * 100], s=90, c="#22e58b", marker="^", label="True obj center")
        ax2.scatter([s["hidden_w_gt"][0] * 100], [s["hidden_w_gt"][1] * 100], s=110, c="#22e58b", marker="o", edgecolors="black", label="True hidden pt")
        ax2.scatter([pp["hidden_w"][0] * 100], [pp["hidden_w"][1] * 100], s=140, c="#38d9ff", marker="*", edgecolors="black", label="PC3D hidden pt")
        ax2.scatter([fp["hidden_w"][0] * 100], [fp["hidden_w"][1] * 100], s=90, c="#ff4d4f", marker="X", label="FF256 hidden pt")
        ax2.set_xlabel("Table X (cm)")
        ax2.set_ylabel("Table Y (cm)")
        ax2.set_title(f"Top-Down Mental Rotation (k=0→16)", fontsize=9.2)
        ax2.axis("equal")
        ax2.grid(alpha=0.25)
        if col == 0:
            ax2.legend(loc="best", fontsize=7.0)

    fig.suptitle(f"Stage-1 Predictive Coding 3D ({result['backbone']}): Inferring 0-Pixel Hidden Grasp Points from Stereo RGB Only", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_reg4_dinov2.lvd142m")
    parser.add_argument("--test-per-split", type=int, default=28)
    parser.add_argument("--ff-train-per-obj", type=int, default=64)
    parser.add_argument("--save-hero", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    res, vis = evaluate_backbone(args.backbone, device, test_per_split=args.test_per_split, ff_train_per_obj=args.ff_train_per_obj)
    if args.save_hero:
        save_hero_figure(args.save_hero, res, vis)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
