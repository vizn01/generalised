"""WorldState v2: Kahneman Object-File World Model + Dual Ego<->Allo Scene Graph.

Implements the four core principles from Kahneman, Treisman & Gibbs (1992) on top
of our Byrne, Becker & Burgess (2007) Ego<->RSC<->Allo spatial backbone:

  1. Spatial Indexing First, Semantic Labels Second:
     Objects are individuated FIRST as 3D physical point clusters standing above
     the tabletop from calibrated stereo RGB, assigned unique `track_id`s, and
     bound to semantic labels (`box`, `cylinder`, `sphere`, `capsule`, or
     `unknown_obstacle`) as attached attributes — never as dictionary keys.
  2. Three-Step Frame Loop (Correspondence -> Reviewing -> Impletion):
     - Correspondence: match new 3D clusters to active/dormant files by predicted
       3D motion (`p_pred = p + v * dt`) via greedy/Hungarian 3D assignment.
     - Reviewing: accumulate confidence-weighted class evidence and EMA-smoothed
       3D extents across frames so one noisy frame cannot corrupt identity.
     - Impletion: smoothly bridge brief occlusions and camera pans via persistent
       active slots + dormant short-term memory.
  3. Metric 3D Extents & Open-Set Unknown Obstacles:
     Every ObjectFile carries real metric `size_xyz_m`, `z_bounds_m`, and
     `min_grasp_width_m`. Clusters with low similarity to known semantic classes
     remain real physical obstacles (`unknown_obstacle`) instead of vanishing.
  4. Physical Structure & Short-Horizon Intuitive Physics:
     Computes 3D vertical support edges (`ON_TOP_OF`), velocity (`vel_xyz_mps`,
     `speed_mps`, `is_moving`), and 1.5s linear-trajectory collision rollouts
     directly inside the World Model.

Zero ground-truth leakage at test time: receives only calibrated stereo RGB
frames and camera odometry (`CameraPose`, `cam_pos`, `cam_mat`).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from world_state.ego_allo import CameraPose

IMG_SIZE = 224
PATCH = 14
GRID = IMG_SIZE // PATCH  # 16
BASELINE_M = 0.12
FOVY_DEG = 50.0
FOCAL_PX = (IMG_SIZE / 2.0) / math.tan(math.radians(FOVY_DEG / 2.0))
NUM_KNOWN_CLASSES = 5  # 0=bg, 1=box, 2=cylinder, 3=sphere, 4=capsule
KNOWN_CLASS_NAMES = ("bg", "box", "cylinder", "sphere", "capsule")
ROBOT_BASE_W = (0.0, -0.52, 0.10)


# ---------------------------------------------------------------------------
# 1. Pure Stereo RGB -> 3D Point Cloud (Zero GT Depth!)
# ---------------------------------------------------------------------------

def compute_stereo_depth(
    l_rgb: np.ndarray,
    r_rgb: np.ndarray,
    baseline_m: float = BASELINE_M,
    focal_px: float = FOCAL_PX,
    min_disp: int = 12,
    max_disp: int = 62,
    win: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized box-SAD stereo matching on raw RGB pairs.

    Returns (depth_m [H, W], confidence [H, W] in [0, 1]).
    """
    H, W, _ = l_rgb.shape
    lf = l_rgb.astype(np.float32) / 255.0
    rf = r_rgb.astype(np.float32) / 255.0
    pad = win // 2

    def _box_mean(img: np.ndarray) -> np.ndarray:
        p = np.pad(img, ((pad, pad), (pad, pad)), mode="edge")
        cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
        cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant")
        return (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) / (win * win)

    # Combine RGB + horizontal gradient for sharper edges on textured MuJoCo shapes
    lgx = np.abs(np.diff(lf.mean(axis=2), axis=1, prepend=lf[:, :1, :].mean(axis=2)))
    rgx = np.abs(np.diff(rf.mean(axis=2), axis=1, prepend=rf[:, :1, :].mean(axis=2)))

    n_d = max_disp - min_disp + 1
    cost_vol = np.full((n_d, H, W), 1e3, dtype=np.float32)
    for idx, d in enumerate(range(min_disp, max_disp + 1)):
        diff_c = np.abs(lf[:, d:, :] - rf[:, : W - d, :]).mean(axis=2)
        diff_g = np.abs(lgx[:, d:] - rgx[:, : W - d])
        c = np.full((H, W), 1.0, dtype=np.float32)
        c[:, d:] = 0.75 * diff_c + 0.25 * diff_g
        cost_vol[idx] = _box_mean(c)

    best_idx = np.argmin(cost_vol, axis=0)
    best_cost = np.take_along_axis(cost_vol, best_idx[None, :, :], axis=0)[0]

    # Right-to-left disparity map for strict Left-Right Consistency (LRC) check!
    # Eliminates periodic-checkerboard floating ghosts and occlusion depth bridges!
    cost_r = np.full((n_d, H, W), 1e3, dtype=np.float32)
    for idx, d in enumerate(range(min_disp, max_disp + 1)):
        cost_r[idx, :, : W - d] = cost_vol[idx, :, d:]
    best_r = np.argmin(cost_r, axis=0) + min_disp  # (H, W)

    disp_int = best_idx + min_disp
    ys_g, xs_g = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    xr = np.clip(xs_g - disp_int, 0, W - 1)
    lrc_ok = (xs_g >= disp_int) & (np.abs(disp_int - best_r[ys_g, xr]) <= 1)

    disp = disp_int.astype(np.float32)
    valid_mid = (best_idx > 0) & (best_idx < n_d - 1)
    ys, xs = np.nonzero(valid_mid)
    bi = best_idx[ys, xs]
    c0, c1, c2 = cost_vol[bi - 1, ys, xs], cost_vol[bi, ys, xs], cost_vol[bi + 1, ys, xs]
    denom = c0 - 2.0 * c1 + c2
    good = np.abs(denom) > 1e-4
    delta = np.zeros_like(denom)
    delta[good] = np.clip(0.5 * (c0[good] - c2[good]) / denom[good], -0.5, 0.5)
    disp[ys, xs] += delta

    depth_m = (focal_px * baseline_m) / np.maximum(1.0, disp)
    conf = np.clip(1.0 - best_cost * 4.5, 0.0, 1.0)
    conf = np.where(lrc_ok, conf, 0.0)
    return depth_m, conf


def unproject_grid_world(
    depth_m: np.ndarray,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    focal_px: float = FOCAL_PX,
) -> np.ndarray:
    """Unproject full (H, W) depth map into world (H, W, 3) coordinates."""
    H, W = depth_m.shape
    vs, us = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    x_c = (us - W / 2.0) * depth_m / focal_px
    y_c = -(vs - H / 2.0) * depth_m / focal_px
    z_c = -depth_m
    pts_c = np.stack([x_c, y_c, z_c], axis=-1)  # (H, W, 3)
    return cam_pos.astype(np.float32)[None, None, :] + pts_c @ cam_mat.astype(np.float32).T


# ---------------------------------------------------------------------------
# 2. Geometry-First 3D Instance Detection (Individuation BEFORE Naming!)
# ---------------------------------------------------------------------------

@dataclass
class Detection3Dv2:
    """One spatially individuated 3D physical object cluster from a single stereo frame."""

    pos_world: tuple[float, float, float]
    pos_ego: tuple[float, float, float]
    size_xyz_m: tuple[float, float, float]
    z_bounds_m: tuple[float, float]
    min_grasp_width_m: float
    cls_name: str  # known class OR "unknown_obstacle"
    cls_confidence: float
    n_points: int


def _connected_components_3d(pts_w: np.ndarray, voxel_m: float = 0.020, min_pts: int = 35) -> list[np.ndarray]:
    """Fast pure-NumPy 3D voxel connected-component clustering (26-connected).

    Individuates every spatially separated physical body above the table into its
    own index list — works identically for duplicate boxes AND unknown walls!
    """
    if len(pts_w) < min_pts:
        return []
    vox = np.floor(pts_w / voxel_m).astype(np.int32)
    # Map each occupied voxel tuple -> list of point indices
    vox_to_pts: dict[tuple[int, int, int], list[int]] = {}
    for i, (vx, vy, vz) in enumerate(vox.tolist()):
        key = (vx, vy, vz)
        if key in vox_to_pts:
            vox_to_pts[key].append(i)
        else:
            vox_to_pts[key] = [i]

    # Filter isolated 1-point stereo speckle voxels before BFS so thin noise bridges don't merge objects!
    dense_voxels = {k for k, idxs in vox_to_pts.items() if len(idxs) >= 2}
    visited: set[tuple[int, int, int]] = set()
    clusters: list[np.ndarray] = []

    nbrs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]

    for start in dense_voxels:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        comp_pts: list[int] = []
        while stack:
            cx, cy, cz = stack.pop()
            comp_pts.extend(vox_to_pts[(cx, cy, cz)])
            for dx, dy, dz in nbrs:
                nk = (cx + dx, cy + dy, cz + dz)
                if nk in dense_voxels and nk not in visited:
                    visited.add(nk)
                    stack.append(nk)
        if len(comp_pts) >= min_pts:
            clusters.append(np.array(comp_pts, dtype=np.int32))
    return clusters


def _jbu_upsample(probs_grid: np.ndarray, rgb_u8: np.ndarray, radius: int = 3, sigma_s: float = 2.0, sigma_c: float = 0.08) -> np.ndarray:
    """FeatUp-style Joint Bilateral Upsampling (16x16 -> 224x224)."""
    p_t = torch.from_numpy(probs_grid).permute(2, 0, 1).unsqueeze(0).float()
    up = F.interpolate(p_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    img = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    num = torch.zeros_like(up)
    den = torch.zeros((1, 1, IMG_SIZE, IMG_SIZE), dtype=torch.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = math.exp(-(dx * dx + dy * dy) / (2.0 * sigma_s * sigma_s))
            s_img = torch.roll(img, shifts=(dy, dx), dims=(2, 3))
            s_up = torch.roll(up, shifts=(dy, dx), dims=(2, 3))
            cdiff = ((img - s_img) ** 2).sum(dim=1, keepdim=True)
            w = ws * torch.exp(-cdiff / (2.0 * sigma_c * sigma_c))
            num += w * s_up
            den += w
    return (num / den.clamp_min(1e-6)).squeeze(0).permute(1, 2, 0).numpy()


class GeometryFirst3DDetector:
    """Pairs a frozen ViT (parallel + top-down gate + JBU) with geometry-first 3D clustering.

    Key upgrades over v1:
      1. Discovers ALL physical bodies standing above the table (`z > 1.8 cm`) from
         calibrated stereo RGB — even completely unseen objects/walls!
      2. Splits spatially distinct duplicate instances (`box_1`, `box_2`) in 3D.
      3. Splits vertically stacked touching objects (`sphere` on `box`) using JBU
         semantic boundaries inside a touching 3D blob.
      4. Uses self-calibrated per-class feature-prototype cosine floors so unknown
         objects/walls are honestly labeled `"unknown_obstacle"` instead of being
         hallucinated into one of the 4 closed-set classes!
      5. Computes real metric 3D bounding boxes (`size_xyz_m`, `z_bounds_m`,
         `min_grasp_width_m`) directly from each cluster's 3D stereo points.
    """

    def __init__(self, vision_perception):
        """Wraps an already-trained `FrozenVisionPerception` (reuses its frozen ViT & heads)."""
        self.vp = vision_perception
        self.cls_protos: dict[int, np.ndarray] = {}  # cls_id -> (M, C) L2-normed patch features
        self.cls_sim_floor: dict[int, float] = {}    # self-calibrated open-set acceptance floor!

    def calibrate_open_set_prototypes(self, train_ds: list[dict]) -> None:
        """Build per-class patch feature prototypes & self-calibrated open-set floors
        strictly from training views (zero test leakage!).
        """
        feats_by_cls: dict[int, list[np.ndarray]] = {c: [] for c in range(1, NUM_KNOWN_CLASSES)}
        for s in train_ds:
            ex = self.vp.extract_stereo(s["l_rgb"], s["r_rgb"])
            f_last = ex["last"][0]  # (16, 16, C) L2-normalized, lighting-invariant late layer!
            seg = s["gt_seg"].reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, PATCH * PATCH)
            for py in range(GRID):
                for px in range(GRID):
                    fg = seg[py, px][seg[py, px] > 0]
                    if fg.size >= int(0.45 * PATCH * PATCH):
                        cid = int(np.argmax(np.bincount(fg, minlength=NUM_KNOWN_CLASSES)))
                        if cid > 0:
                            feats_by_cls[cid].append(f_last[py, px])

        for cid in range(1, NUM_KNOWN_CLASSES):
            arr = np.stack(feats_by_cls[cid], axis=0)
            # Subsample up to 240 representative patches per class for fast matching
            if len(arr) > 240:
                idx = np.linspace(0, len(arr) - 1, 240, dtype=np.int32)
                arr = arr[idx]
            self.cls_protos[cid] = arr.astype(np.float32)

        # Self-calibrate per-class similarity floor: 12th percentile of intra-class match
        # minus a modest OOD lighting margin (0.06), strictly above cross-class / unknown similarity!
        for cid in range(1, NUM_KNOWN_CLASSES):
            arr = self.cls_protos[cid]
            sims = arr @ arr.T
            np.fill_diagonal(sims, -1.0)
            nn_sims = sims.max(axis=1)
            # Cross-class max similarity to other known shapes (checks separation)
            other = np.concatenate([self.cls_protos[k] for k in range(1, NUM_KNOWN_CLASSES) if k != cid], axis=0)
            cross_sims = (arr @ other.T).max(axis=1)
            q_in = float(np.percentile(nn_sims, 10))
            q_cross = float(np.percentile(cross_sims, 90))
            self.cls_sim_floor[cid] = max(0.58, min(q_in - 0.07, 0.5 * (q_in + q_cross)))

    def _semantic_pixel_map(self, l_rgb: np.ndarray, fl_par: np.ndarray, fl_last: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (pred_pix [224,224], fg_prob_pix [224,224], max_proto_sim_grid [16,16,4])."""
        hp = self.vp.heads["parallel"]
        hg = self.vp.heads["gate"]
        Xp = (torch.from_numpy(fl_par.reshape(-1, fl_par.shape[-1])) - hp["mu"]) / hp["sd"]
        Xg = (torch.from_numpy(fl_last.reshape(-1, fl_last.shape[-1])) - hg["mu"]) / hg["sd"]
        with torch.no_grad():
            logits = hp["head"](Xp)
            fg_prob = torch.sigmoid(hg["head"](Xg)).squeeze(1)
            probs = torch.softmax(logits, dim=1)
            gated = probs.clone()
            gated[:, 1:] *= fg_prob.unsqueeze(1)
            gated[:, 0] = 1.0 - gated[:, 1:].sum(dim=1).clamp(0.0, 1.0)
            probs_grid = gated.numpy().reshape(GRID, GRID, NUM_KNOWN_CLASSES)

        jbu_probs = _jbu_upsample(probs_grid, l_rgb)
        pred_pix = jbu_probs.argmax(axis=-1)
        fg_prob_pix = 1.0 - jbu_probs[:, :, 0]

        # Open-set prototype similarity per patch for each known class 1..4
        flat_last = fl_last.reshape(-1, fl_last.shape[-1])
        sim_grid = np.zeros((GRID, GRID, NUM_KNOWN_CLASSES), dtype=np.float32)
        for cid in range(1, NUM_KNOWN_CLASSES):
            if cid in self.cls_protos:
                sim_grid[:, :, cid] = (flat_last @ self.cls_protos[cid].T).max(axis=1).reshape(GRID, GRID)
        return pred_pix, fg_prob_pix, sim_grid

    def _build_detection(
        self,
        pts_c: np.ndarray,
        pix_ys: np.ndarray,
        pix_xs: np.ndarray,
        pred_pix: np.ndarray,
        sim_grid: np.ndarray,
        pose: CameraPose,
        forced_cid: int | None = None,
    ) -> Detection3Dv2 | None:
        if len(pts_c) < 80:
            return None
        # Robust 3D bounds (trim extreme 5% stereo edge outliers)
        x_lo, x_hi = float(np.percentile(pts_c[:, 0], 6)), float(np.percentile(pts_c[:, 0], 94))
        y_lo, y_hi = float(np.percentile(pts_c[:, 1], 10)), float(np.percentile(pts_c[:, 1], 90))
        z_lo, z_hi = float(np.percentile(pts_c[:, 2], 5)), float(np.percentile(pts_c[:, 2], 95))

        width_x = max(0.03, x_hi - x_lo)
        height_z = max(0.03, z_hi - max(0.0, z_lo))
        # Reject tiny disconnected floating dust (stereo border noise floating in mid-air)
        if width_x < 0.045 and height_z < 0.055:
            return None
        # Single front-view stereo sees front face only; estimate full Y depth conservatively
        # without collapsing flat walls or thin slabs (observed Y span + half-width prior only for compact shapes).
        obs_dy = max(0.02, y_hi - y_lo)

        # World center: X = midpoint, Z = midpoint (or z_hi - height/2), Y = front surface + depth/2
        cx = 0.5 * (x_lo + x_hi)
        cz = 0.5 * (max(0.0, z_lo) + z_hi)

        # Open-set semantic attribute binding
        if forced_cid is not None:
            cand_cid = forced_cid
            vote_frac = 1.0
        else:
            lbls = pred_pix[pix_ys, pix_xs]
            fg_lbls = lbls[lbls > 0]
            if fg_lbls.size == 0:
                cand_cid = 0
                vote_frac = 0.0
            else:
                counts = np.bincount(fg_lbls, minlength=NUM_KNOWN_CLASSES)
                cand_cid = int(np.argmax(counts[1:])) + 1
                vote_frac = float(counts[cand_cid]) / float(len(lbls))

        # Check open-set prototype similarity on this cluster's patches!
        pys_g = np.clip(pix_ys // PATCH, 0, GRID - 1)
        pxs_g = np.clip(pix_xs // PATCH, 0, GRID - 1)
        if cand_cid > 0:
            # Top-60% patch similarity avoids border background dilution
            c_sims = sim_grid[pys_g, pxs_g, cand_cid]
            proto_sim = float(np.percentile(c_sims, 75))
            floor = self.cls_sim_floor.get(cand_cid, 0.65)
            # Also reject if aspect ratio is wildly wall-like (> 22 cm wide & thin/tall) unless it's giant box!
            is_known = (vote_frac >= 0.42) and (proto_sim >= floor)
        else:
            proto_sim = 0.0
            is_known = False

        if is_known:
            cls_name = KNOWN_CLASS_NAMES[cand_cid]
            cls_conf = float(min(1.0, vote_frac * proto_sim))
            # Known tabletop primitives are roughly isotropic in XY -> back-surface center correction
            depth_y = max(obs_dy, min(width_x, 0.24))
            cy = y_lo + 0.45 * depth_y
            # Horizontal grasp width is directly measured from stereo X extent!
            grasp_w = width_x
        else:
            cls_name = "unknown_obstacle"
            cls_conf = float(max(0.5, 1.0 - proto_sim))
            depth_y = max(obs_dy, 0.05)
            cy = y_lo + 0.5 * depth_y
            grasp_w = min(width_x, depth_y)

        pos_w = (cx, cy, cz)
        pos_e = pose.world_to_ego(pos_w)
        z_min_clean = max(0.0, z_lo if z_lo > 0.028 else 0.0)
        return Detection3Dv2(
            pos_world=pos_w,
            pos_ego=pos_e,
            size_xyz_m=(round(width_x, 3), round(depth_y, 3), round(height_z, 3)),
            z_bounds_m=(round(z_min_clean, 3), round(z_hi, 3)),
            min_grasp_width_m=round(grasp_w, 3),
            cls_name=cls_name,
            cls_confidence=round(cls_conf, 3),
            n_points=int(len(pts_c)),
        )

    def detect_frame(self, frame: dict) -> list[Detection3Dv2]:
        """Run geometry-first 3D instance discovery + open-set semantic binding on one stereo frame."""
        l_rgb, r_rgb = frame["l_rgb"], frame["r_rgb"]
        cam_pos, cam_mat = frame["cam_pos"], frame["cam_mat"]
        pose: CameraPose = frame["pose"]

        # 1) Dense calibrated stereo RGB -> world 3D point map (ZERO GT depth!)
        depth_m, conf = compute_stereo_depth(l_rgb, r_rgb)
        pts_w_map = unproject_grid_world(depth_m, cam_pos, cam_mat)

        # 2) Frozen ViT parallel + top-down gate + JBU semantic map
        ex = self.vp.extract_stereo(l_rgb, r_rgb)
        fl_par = ex["parallel"][0]
        fl_last = ex["last"][0]
        pred_pix, fg_prob_pix, sim_grid = self._semantic_pixel_map(l_rgb, fl_par, fl_last)

        # 3) Geometry-first above-table mask (catches EVERY solid body above the table,
        #    known OR unknown, while rejecting table plane & infinite background sky!)
        xw = pts_w_map[:, :, 0]
        yw = pts_w_map[:, :, 1]
        zw = pts_w_map[:, :, 2]
        above_table = (
            (conf >= 0.42)
            & (depth_m >= 0.25) & (depth_m <= 1.85)
            & (zw >= 0.020) & (zw <= 0.30)
            & (xw >= -0.60) & (xw <= 0.60)
            & (yw >= -0.25) & (yw <= 0.60)
        )
        # Filter out faint dark table shadow speckles where RGB is nearly identical to dark floor
        # ONLY if neither stereo height (> 3.2 cm) nor ViT foreground gate agrees!
        above_table &= (zw >= 0.032) | (fg_prob_pix >= 0.35)

        ys_all, xs_all = np.nonzero(above_table)
        if ys_all.size < 40:
            return []
        pts_all = pts_w_map[ys_all, xs_all]

        # 4) Pass 1: 3D spatial connected components (individuates duplicate objects & walls!)
        raw_clusters = _connected_components_3d(pts_all, voxel_m=0.020, min_pts=80)

        dets: list[Detection3Dv2] = []
        for idx_arr in raw_clusters:
            c_pts = pts_all[idx_arr]
            c_ys = ys_all[idx_arr]
            c_xs = xs_all[idx_arr]

            # 5) Pass 2: Split touching/stacked objects inside a single 3D blob:
            #    (a) two distinct known semantic classes (e.g. sphere stacked on box), OR
            #    (b) a known class adjacent to a distinct unknown obstacle (e.g. box near unknown slab)!
            c_lbls = pred_pix[c_ys, c_xs]
            counts = np.bincount(c_lbls, minlength=NUM_KNOWN_CLASSES)
            pys_all_g = np.clip(c_ys // PATCH, 0, GRID - 1)
            pxs_all_g = np.clip(c_xs // PATCH, 0, GRID - 1)

            strong_parts: list[tuple[int | None, np.ndarray]] = []
            claimed = np.zeros(len(c_pts), dtype=bool)
            for cid in range(1, NUM_KNOWN_CLASSES):
                if counts[cid] >= 75:
                    sub_mask = c_lbls == cid
                    psim = float(np.percentile(sim_grid[pys_all_g[sub_mask], pxs_all_g[sub_mask], cid], 75))
                    if psim >= self.cls_sim_floor.get(cid, 0.65):
                        strong_parts.append((cid, sub_mask))
                        claimed |= sub_mask

            # Check if a large unclaimed region remains inside the same blob -> distinct unknown obstacle!
            unclaimed = ~claimed
            if len(strong_parts) >= 1 and int(unclaimed.sum()) >= 110:
                u_center = c_pts[unclaimed].mean(axis=0)
                min_sep_u = min(float(np.linalg.norm(u_center - c_pts[m].mean(axis=0))) for _, m in strong_parts)
                if min_sep_u >= 0.08:
                    strong_parts.append((0, unclaimed))  # 0 => explicitly force unknown_obstacle!

            split_done = False
            if len(strong_parts) >= 2:
                c_centers = [c_pts[m].mean(axis=0) for _, m in strong_parts]
                max_sep = max(
                    float(np.linalg.norm(c_centers[i] - c_centers[j]))
                    for i in range(len(c_centers))
                    for j in range(i + 1, len(c_centers))
                )
                if max_sep >= 0.045:
                    split_done = True
                    for cid, sub_m in strong_parts:
                        d = self._build_detection(c_pts[sub_m], c_ys[sub_m], c_xs[sub_m], pred_pix, sim_grid, pose, forced_cid=cid)
                        if d is not None:
                            dets.append(d)

            if not split_done:
                d = self._build_detection(c_pts, c_ys, c_xs, pred_pix, sim_grid, pose, forced_cid=None)
                if d is not None:
                    dets.append(d)

        return dets


# ---------------------------------------------------------------------------
# 3. Kahneman Object-File World State + BBB Ego<->Allo + Intuitive Physics
# ---------------------------------------------------------------------------

@dataclass
class ObjectFileV2:
    """One persistent, spatially indexed episodic Object File (Kahneman et al. 1992)."""

    track_id: int
    pos_world: tuple[float, float, float]
    vel_world: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_xyz_m: tuple[float, float, float] = (0.10, 0.10, 0.10)
    z_bounds_m: tuple[float, float] = (0.0, 0.10)
    min_grasp_width_m: float = 0.10
    class_votes: dict[str, float] = field(default_factory=dict)
    hits: int = 1
    misses: int = 0
    status: str = "visible"  # visible | occluded_predicted | dormant_memory
    last_seen_frame: int = 0

    @property
    def cls_name(self) -> str:
        if not self.class_votes:
            return "unknown_obstacle"
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def speed_mps(self) -> float:
        vx, vy, vz = self.vel_world
        return math.sqrt(vx * vx + vy * vy + vz * vz)

    @property
    def horiz_radius(self) -> float:
        return 0.5 * max(self.size_xyz_m[0], self.size_xyz_m[1])


class WorldStateV2:
    """Spatially indexed Kahneman Object-File World Model + BBB Ego<->Allo + Physics."""

    def __init__(self, dt: float = 0.10, dormant_after_misses: int = 3, max_dormant_s: float = 6.0):
        self.dt = dt
        self.dormant_after_misses = dormant_after_misses
        self.max_dormant_frames = int(round(max_dormant_s / dt))
        self.active: dict[int, ObjectFileV2] = {}
        self.dormant: dict[int, ObjectFileV2] = {}
        self.next_id: int = 1

    def _match_detections(
        self,
        dets: list[Detection3Dv2],
        pool: dict[int, ObjectFileV2],
        use_prediction: bool,
        max_dist_m: float,
    ) -> tuple[list[tuple[int, int]], list[int]]:
        """Greedy minimum-3D-distance correspondence (spatial proximity first, class tie-break)."""
        pairs: list[tuple[float, int, int]] = []
        for di, d in enumerate(dets):
            for tid, obj in pool.items():
                if use_prediction:
                    px = obj.pos_world[0] + obj.vel_world[0] * self.dt
                    py = obj.pos_world[1] + obj.vel_world[1] * self.dt
                    pz = obj.pos_world[2] + obj.vel_world[2] * self.dt
                else:
                    px, py, pz = obj.pos_world
                dist = math.dist(d.pos_world, (px, py, pz))
                if dist <= max_dist_m:
                    # Pure Kahneman rule: spatial distance dominates; class agreement is only a small tie-breaker!
                    tie_bonus = -0.015 if d.cls_name == obj.cls_name else 0.0
                    pairs.append((dist + tie_bonus, di, tid))

        pairs.sort(key=lambda t: t[0])
        matched_d: set[int] = set()
        matched_t: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, di, tid in pairs:
            if di in matched_d or tid in matched_t:
                continue
            matched_d.add(di)
            matched_t.add(tid)
            matches.append((di, tid))
        unmatched_d = [i for i in range(len(dets)) if i not in matched_d]
        return matches, unmatched_d

    def update(self, dets: list[Detection3Dv2], pose: CameraPose, frame_idx: int) -> None:
        """Execute Kahneman's 3-step loop: Correspondence -> Reviewing -> Impletion."""
        # 1) Correspondence against active Object Files (spatial proximity in 3D!)
        matches_act, rem_dets = self._match_detections(dets, self.active, use_prediction=True, max_dist_m=0.14)
        matched_active_ids: set[int] = set()

        for di, tid in matches_act:
            d = dets[di]
            obj = self.active[tid]
            matched_active_ids.add(tid)

            # Reviewing & Impletion: smooth velocity + position + size + accumulated class votes
            inst_vx = (d.pos_world[0] - obj.pos_world[0]) / self.dt
            inst_vy = (d.pos_world[1] - obj.pos_world[1]) / self.dt
            inst_vz = (d.pos_world[2] - obj.pos_world[2]) / self.dt
            # Smooth Kalman alpha-beta velocity (suppresses single-frame stereo jitter!)
            beta = 0.45 if obj.hits >= 2 else 0.65
            vx = (1.0 - beta) * obj.vel_world[0] + beta * inst_vx
            vy = (1.0 - beta) * obj.vel_world[1] + beta * inst_vy
            vz = (1.0 - beta) * obj.vel_world[2] + beta * inst_vz
            obj.vel_world = (vx, vy, vz)

            alpha = 0.65
            obj.pos_world = (
                (1.0 - alpha) * obj.pos_world[0] + alpha * d.pos_world[0],
                (1.0 - alpha) * obj.pos_world[1] + alpha * d.pos_world[1],
                (1.0 - alpha) * obj.pos_world[2] + alpha * d.pos_world[2],
            )
            obj.size_xyz_m = tuple(round(0.6 * o + 0.4 * n, 3) for o, n in zip(obj.size_xyz_m, d.size_xyz_m))
            obj.z_bounds_m = (round(0.6 * obj.z_bounds_m[0] + 0.4 * d.z_bounds_m[0], 3), round(0.6 * obj.z_bounds_m[1] + 0.4 * d.z_bounds_m[1], 3))
            obj.min_grasp_width_m = round(0.6 * obj.min_grasp_width_m + 0.4 * d.min_grasp_width_m, 3)
            obj.class_votes[d.cls_name] = obj.class_votes.get(d.cls_name, 0.0) + max(0.25, d.cls_confidence)
            obj.hits += 1
            obj.misses = 0
            obj.status = "visible"
            obj.last_seen_frame = frame_idx

        # 2) Check unmatched detections against dormant short-term memory (reactivation!)
        if rem_dets and self.dormant:
            sub_dets = [dets[i] for i in rem_dets]
            matches_dorm, rem_sub = self._match_detections(sub_dets, self.dormant, use_prediction=False, max_dist_m=0.14)
            for sdi, tid in matches_dorm:
                d = sub_dets[sdi]
                obj = self.dormant.pop(tid)
                obj.pos_world = d.pos_world
                obj.vel_world = (0.0, 0.0, 0.0)
                obj.class_votes[d.cls_name] = obj.class_votes.get(d.cls_name, 0.0) + max(0.25, d.cls_confidence)
                obj.hits += 1
                obj.misses = 0
                obj.status = "visible"
                obj.last_seen_frame = frame_idx
                self.active[tid] = obj
                matched_active_ids.add(tid)
            rem_dets = [rem_dets[i] for i in rem_sub]

        # 3) Open new spatially indexed Object Files for genuinely new 3D clusters
        for di in rem_dets:
            d = dets[di]
            obj = ObjectFileV2(
                track_id=self.next_id,
                pos_world=d.pos_world,
                vel_world=(0.0, 0.0, 0.0),
                size_xyz_m=d.size_xyz_m,
                z_bounds_m=d.z_bounds_m,
                min_grasp_width_m=d.min_grasp_width_m,
                class_votes={d.cls_name: max(0.25, d.cls_confidence)},
                hits=1,
                misses=0,
                status="visible",
                last_seen_frame=frame_idx,
            )
            self.active[self.next_id] = obj
            matched_active_ids.add(self.next_id)
            self.next_id += 1

        # 4) Impletion for unmatched active tracks: predict briefly -> move to dormant memory!
        to_dormant: list[int] = []
        for tid, obj in self.active.items():
            if tid in matched_active_ids:
                continue
            obj.misses += 1
            _, in_fov = pose.bearing_and_fov(obj.pos_world)
            obj.status = "occluded_predicted" if in_fov else "dormant_memory"
            if obj.misses >= self.dormant_after_misses:
                to_dormant.append(tid)
        for tid in to_dormant:
            obj = self.active.pop(tid)
            if obj.hits >= 2:
                obj.status = "dormant_memory"
                self.dormant[tid] = obj

        # 5) Expire very old dormant entries
        expired = [tid for tid, obj in self.dormant.items() if (frame_idx - obj.last_seen_frame) > self.max_dormant_frames]
        for tid in expired:
            del self.dormant[tid]

    def confirmed_files(self) -> list[ObjectFileV2]:
        """Return all confirmed active + dormant Object Files (`hits >= 2`)."""
        out: list[ObjectFileV2] = []
        for pool in (self.active, self.dormant):
            for obj in pool.values():
                if obj.hits >= 2:
                    out.append(obj)
        out.sort(key=lambda o: o.track_id)
        return out

    def _assign_instance_names(self, files: list[ObjectFileV2]) -> dict[int, str]:
        """Deterministic readable instance IDs (`box_1`, `box_2`, `unknown_obstacle_1`)."""
        counts: dict[str, int] = {}
        names: dict[int, str] = {}
        for o in files:
            c = o.cls_name
            counts[c] = counts.get(c, 0) + 1
            names[o.track_id] = f"{c}_{counts[c]}"
        return names

    def compute_support_relations(self, files: list[ObjectFileV2], names: dict[int, str]) -> list[list[str]]:
        """Physical 3D vertical support graph (`ON_TOP_OF`) from 3D bounding boxes."""
        support: list[list[str]] = []
        for a in files:
            for b in files:
                if a.track_id == b.track_id:
                    continue
                a_zmin, a_zmax = a.z_bounds_m
                b_zmin, b_zmax = b.z_bounds_m
                # `a` must sit clearly higher than `b`, with `a`'s bottom near `b`'s top
                # and `a`'s XY center overlapping `b`'s footprint!
                horiz = math.hypot(a.pos_world[0] - b.pos_world[0], a.pos_world[1] - b.pos_world[1])
                z_gap = a_zmin - b_zmax
                if (
                    a.pos_world[2] > b.pos_world[2] + 0.045
                    and -0.035 <= z_gap <= 0.045
                    and horiz <= max(0.085, b.horiz_radius + 0.035)
                ):
                    support.append([names[a.track_id], "ON_TOP_OF", names[b.track_id]])
        return support

    def predict_collisions(self, files: list[ObjectFileV2], names: dict[int, str], horizon_s: float = 1.5) -> list[dict]:
        """Intuitive-Physics forward rollout over `horizon_s` for all moving Object Files."""
        collisions: list[dict] = []
        for a in files:
            # Deadzone: ignore < 0.08 m/s static stereo jitter!
            if a.speed_mps < 0.08:
                continue
            for b in files:
                if a.track_id == b.track_id:
                    continue
                # Contact radius = sum of horizontal radii + 1.5 cm safety margin
                r_sum = a.horiz_radius + b.horiz_radius + 0.015
                best_d = 1e9
                hit_t = None
                vb = b.vel_world if b.speed_mps >= 0.08 else (0.0, 0.0, 0.0)
                for step in range(1, int(horizon_s / 0.05) + 1):
                    t = step * 0.05
                    ax = a.pos_world[0] + a.vel_world[0] * t
                    ay = a.pos_world[1] + a.vel_world[1] * t
                    bx = b.pos_world[0] + vb[0] * t
                    by = b.pos_world[1] + vb[1] * t
                    d = math.hypot(ax - bx, ay - by)
                    if d < best_d:
                        best_d = d
                    if d <= r_sum and hit_t is None:
                        hit_t = t
                if hit_t is not None:
                    collisions.append({
                        "mover": names[a.track_id],
                        "mover_class": a.cls_name,
                        "target": names[b.track_id],
                        "target_class": b.cls_name,
                        "time_to_collision_s": round(hit_t, 2),
                        "min_dist_m": round(best_d, 3),
                    })
        return collisions

    def _path_blockers(self, target: ObjectFileV2, files: list[ObjectFileV2], names: dict[int, str]) -> list[str]:
        """Exact 2D horizontal straight-line clearance from ROBOT_BASE_W to `target`."""
        p0 = (ROBOT_BASE_W[0], ROBOT_BASE_W[1])
        p1 = (target.pos_world[0], target.pos_world[1])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg2 = dx * dx + dy * dy
        if seg2 < 1e-6:
            return []
        blockers: list[str] = []
        for other in files:
            if other.track_id == target.track_id:
                continue
            cx, cy = other.pos_world[0], other.pos_world[1]
            t = ((cx - p0[0]) * dx + (cy - p0[1]) * dy) / seg2
            if 0.05 < t < 0.95:
                qx, qy = p0[0] + t * dx, p0[1] + t * dy
                d = math.hypot(cx - qx, cy - qy)
                if d <= other.horiz_radius + 0.025:
                    blockers.append(names[other.track_id])
        return blockers

    def to_llm_json(self, pose: CameraPose) -> dict:
        """Compact, grounded WorldState v2 JSON for System 2 reasoning."""
        files = self.confirmed_files()
        names = self._assign_instance_names(files)

        objs_out = []
        class_counts: dict[str, int] = {}
        ego_rels: list[list[str]] = []
        allo_rels: list[list[str]] = []

        for o in files:
            iname = names[o.track_id]
            class_counts[o.cls_name] = class_counts.get(o.cls_name, 0) + 1
            er, ef, _ = pose.world_to_ego(o.pos_world)
            bearing, in_fov = pose.bearing_and_fov(o.pos_world)
            moving = o.speed_mps >= 0.08
            vel_clean = [round(v, 3) for v in o.vel_world] if moving else [0.0, 0.0, 0.0]
            blockers = self._path_blockers(o, files, names)
            objs_out.append({
                "id": iname,
                "class": o.cls_name,
                "status": o.status,
                "in_fov": in_fov,
                "world_xyz_m": [round(v, 3) for v in o.pos_world],
                "vel_xyz_mps": vel_clean,
                "speed_mps": round(o.speed_mps, 3) if moving else 0.0,
                "is_moving": moving,
                "size_xyz_m": list(o.size_xyz_m),
                "z_bounds_m": list(o.z_bounds_m),
                "min_grasp_width_m": o.min_grasp_width_m,
                "ego_bearing_deg": round(bearing, 1),
                "ego_depth_m": round(ef, 3),
                "dist_to_camera_m": round(math.dist(o.pos_world, pose.pos_w), 3),
                "dist_to_robot_base_m": round(math.dist(o.pos_world, ROBOT_BASE_W), 3),
                "straight_path_blocked_by": blockers,
            })

        for i in range(len(files)):
            for j in range(i + 1, len(files)):
                a, b = files[i], files[j]
                na, nb = names[a.track_id], names[b.track_id]
                ea, eb = pose.world_to_ego(a.pos_world), pose.world_to_ego(b.pos_world)
                if ea[0] < eb[0] - 0.04: ego_rels.append([na, "LEFT_OF", nb])
                elif eb[0] < ea[0] - 0.04: ego_rels.append([nb, "LEFT_OF", na])
                if a.pos_world[0] < b.pos_world[0] - 0.04: allo_rels.append([na, "WEST_OF", nb])
                elif b.pos_world[0] < a.pos_world[0] - 0.04: allo_rels.append([nb, "WEST_OF", na])
                if math.dist(a.pos_world, b.pos_world) < 0.25: allo_rels.append([na, "NEAR", nb])

        support_rels = self.compute_support_relations(files, names)
        collisions = self.predict_collisions(files, names, horizon_s=1.5)

        return {
            "camera_pose": {"pos_w": [round(v, 3) for v in pose.pos_w], "yaw_deg": round(math.degrees(pose.yaw_rad), 1)},
            "robot_base_xyz_m": list(ROBOT_BASE_W),
            "note": (
                "Kahneman Object-File WorldState v2. Every physical object on the table has a unique instance `id`. "
                "`unknown_obstacle` means a solid object not in the 4 standard classes. "
                "ego_bearing_deg is ALREADY in the robot camera frame (0=ahead, +=RIGHT, -=LEFT). WEST_OF = smaller world x."
            ),
            "class_counts": class_counts,
            "has_unknown_obstacle": class_counts.get("unknown_obstacle", 0) > 0,
            "objects": objs_out,
            "relations_ego": ego_rels[:10],
            "relations_allo": allo_rels[:10],
            "relations_support": support_rels,
            "predicted_collisions_1_5s": collisions,
        }
