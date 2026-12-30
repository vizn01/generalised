"""Step 1 Benchmark: Parietal Window (PW) <-> Retrosplenial (RSC) <-> BVCs.

Tests Step 1 of the Byrne, Becker & Burgess (2007) Ego<->Allo neural circuit
in real MuJoCo 360-degree stereo RGB scenes (zero GT depth, zero GT boxes!)
against two baselines on the exact same stereo observations:
  1. `ego_only_baseline`: single-view egocentric PW only (no allocentric map).
  2. `ws2_aabb_baseline`: WorldState v2 axis-aligned 3D bounding-box clusters.
  3. `bbb_step1_pw_rsc_bvc`: Step 1 neural PW <-> RSC(HD) <-> BVCs circuit.

Metrics (scored against exact MuJoCo oriented-wall ground truth):
  - Full 360-degree allocentric boundary map F1 & IoU.
  - Top-down egocentric recall F1 & median radial ray error (cm) at held-out
    novel headings (bottom-up vision OFF: BVCs -> RSC -> PW).
  - Free-space false occupancy rate (%) — tests whether diagonal walls and
    L-corners bloat into open navigable space.
  - Allocentric rotation stability (cm) across overlapping camera views.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from spatial_memory.bbb_ego_allo import (
    BBBEgoAlloStep1,
    ParietalWindow,
    PolarGridSpec,
    wrap_pi,
)
from world_state.world_state_v2 import _connected_components_3d, compute_stereo_depth

IMG_W = 224
IMG_H = 224
BASELINE_M = 0.12
FOVY_DEG = 56.0
FOCAL_PX = (IMG_H / 2.0) / math.tan(math.radians(FOVY_DEG / 2.0))
CAM_Z = 0.42
FLOOR_Z = 0.0
WALL_H = 0.24


def _build_arena_xml(walls: list[dict]) -> str:
    """Create a MuJoCo arena XML with textured floor and oriented textured walls."""
    wall_xml = []
    for idx, w in enumerate(walls):
        cx, cy = w["center"]
        lx, ly = w["size_xy"]  # half-sizes in meters
        yaw = w["yaw_rad"]
        qw = math.cos(0.5 * yaw)
        qz = math.sin(0.5 * yaw)
        mat = f"wall_mat_{idx % 4}"
        wall_xml.append(
            f'<geom name="wall_{idx}" type="box" '
            f'pos="{cx:.4f} {cy:.4f} {WALL_H * 0.5:.4f}" '
            f'quat="{qw:.5f} 0 0 {qz:.5f}" '
            f'size="{lx:.4f} {ly:.4f} {WALL_H * 0.5:.4f}" material="{mat}"/>'
        )

    walls_str = "\n    ".join(wall_xml)
    return f"""
<mujoco model="bbb_step1_arena">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.28 0.28 0.28" specular="0.15 0.15 0.15"/>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
  </visual>
  <asset>
    <texture name="floor_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.16 0.17 0.20" rgb2="0.22 0.23 0.27"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="14 14" reflectance="0.05"/>

    <texture name="wtex_0" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.78 0.34 0.26" rgb2="0.58 0.22 0.16"/>
    <material name="wall_mat_0" texture="wtex_0" texrepeat="5 3"/>

    <texture name="wtex_1" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.24 0.62 0.78" rgb2="0.16 0.44 0.58"/>
    <material name="wall_mat_1" texture="wtex_1" texrepeat="5 3"/>

    <texture name="wtex_2" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.72 0.72 0.74" rgb2="0.48 0.48 0.52"/>
    <material name="wall_mat_2" texture="wtex_2" texrepeat="5 3"/>

    <texture name="wtex_3" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.34 0.74 0.42" rgb2="0.22 0.54 0.28"/>
    <material name="wall_mat_3" texture="wtex_3" texrepeat="5 3"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.6" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" pos="0 0 0" size="4 4 0.1" material="floor_mat"/>

    <!-- Rotating stereo rig at arena center (0, 0, CAM_Z) -->
    <body name="head" mocap="true" pos="0 0 {CAM_Z:.4f}">
      <camera name="left_cam"  pos="{-BASELINE_M/2:.4f} 0 0" xyaxes="1 0 0 0 0 1" fovy="{FOVY_DEG:.1f}"/>
      <camera name="right_cam" pos="{BASELINE_M/2:.4f} 0 0"  xyaxes="1 0 0 0 0 1" fovy="{FOVY_DEG:.1f}"/>
    </body>

    {walls_str}
  </worldbody>
</mujoco>
"""


def _sample_scene_walls(rng: random.Random) -> list[dict]:
    """Generate a 360-degree arena with angled walls, an L-corner, and a pillar."""
    walls: list[dict] = []

    # 1) L-shaped corner placed at a random quadrant (tests interior free-space preservation!)
    base_ang = rng.uniform(-math.pi, math.pi)
    r_corner = rng.uniform(0.72, 0.96)
    cx = r_corner * math.sin(base_ang)
    cy = r_corner * math.cos(base_ang)
    arm_len = rng.uniform(0.16, 0.22)  # half-length (full length 32-44 cm)
    thick = 0.032
    rot = rng.uniform(0.0, 2.0 * math.pi)
    # Two orthogonal arms meeting at (cx, cy)
    ax1 = cx + arm_len * math.cos(rot)
    ay1 = cy + arm_len * math.sin(rot)
    ax2 = cx - arm_len * math.sin(rot)
    ay2 = cy + arm_len * math.cos(rot)
    walls.append({"center": (ax1, ay1), "size_xy": (arm_len, thick), "yaw_rad": rot})
    walls.append({"center": (ax2, ay2), "size_xy": (arm_len, thick), "yaw_rad": rot + math.pi / 2.0})

    # 2) Two additional angled walls in other sectors around the 360-degree ring
    for sector_idx in (1, 2):
        ang = wrap_pi(base_ang + sector_idx * (2.0 * math.pi / 3.0) + rng.uniform(-0.35, 0.35))
        dist = rng.uniform(0.62, 1.05)
        wx = dist * math.sin(ang)
        wy = dist * math.cos(ang)
        # Deliberately tilt wall relative to world axes (25-65 deg) so AABB bloats
        yaw = rng.choice((-1.0, 1.0)) * rng.uniform(math.radians(25), math.radians(65))
        half_l = rng.uniform(0.14, 0.22)
        walls.append({"center": (wx, wy), "size_xy": (half_l, 0.032), "yaw_rad": yaw})

    # 3) One compact pillar/block at a random angle
    p_ang = wrap_pi(base_ang + math.pi + rng.uniform(-0.45, 0.45))
    p_dist = rng.uniform(0.55, 0.95)
    walls.append({
        "center": (p_dist * math.sin(p_ang), p_dist * math.cos(p_ang)),
        "size_xy": (0.065, 0.065),
        "yaw_rad": rng.uniform(0.0, math.pi / 2.0),
    })

    # Ensure no wall touches the central camera rig (r > 0.30 m)
    safe_walls = []
    for w in walls:
        if math.hypot(w["center"][0], w["center"][1]) >= 0.42:
            safe_walls.append(w)
    return safe_walls


def _set_head_direction(model: mujoco.MjModel, data: mujoco.MjData, hd_rad: float) -> None:
    """Rotate mocap stereo head to compass heading `hd_rad` (0 = +Y_w, +pi/2 = +X_w)."""
    # In MuJoCo Z-up, right-handed rotation around +Z by angle (-hd_rad) rotates
    # +Y_w toward +X_w when hd_rad > 0 (clockwise compass heading).
    z_rot = -hd_rad
    mid = model.body("head").mocapid[0]
    data.mocap_pos[mid] = [0.0, 0.0, CAM_Z]
    data.mocap_quat[mid] = [math.cos(0.5 * z_rot), 0.0, 0.0, math.sin(0.5 * z_rot)]
    mujoco.mj_forward(model, data)


def _stereo_rgb_to_ego_boundary_points(
    l_rgb: np.ndarray,
    r_rgb: np.ndarray,
) -> np.ndarray:
    """Zero-GT-depth LRC stereo RGB -> 2D egocentric boundary points (right_m, fwd_m)."""
    depth, conf = compute_stereo_depth(
        l_rgb, r_rgb, baseline_m=BASELINE_M, focal_px=FOCAL_PX, min_disp=12, max_disp=72, win=5
    )
    ys, xs = np.meshgrid(np.arange(IMG_H, dtype=np.float32), np.arange(IMG_W, dtype=np.float32), indexing="ij")
    # Camera frame: right = +x, forward = +d, up = -(y - H/2)*d/f
    # Left camera sits at (-BASELINE/2, 0, CAM_Z) in head frame
    right_m = -BASELINE_M * 0.5 + (xs - IMG_W * 0.5) * depth / FOCAL_PX
    fwd_m = depth
    z_w = CAM_Z - (ys - IMG_H * 0.5) * depth / FOCAL_PX

    # Keep only confident stereo points standing above the floor (walls/obstacles)
    mask = (
        (conf >= 0.48)
        & (depth >= 0.25)
        & (depth <= 1.40)
        & (z_w >= FLOOR_Z + 0.065)
        & (z_w <= WALL_H + 0.08)
    )
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float32)
    return np.stack([right_m[mask], fwd_m[mask]], axis=-1).astype(np.float32)


def _gt_ray_distance_to_obb(
    dx: float, dy: float, cx: float, cy: float, lx: float, ly: float, yaw: float
) -> float | None:
    """Exact 2D ray-OBB intersection distance from origin along unit ray (dx, dy)."""
    c, s = math.cos(-yaw), math.sin(-yaw)
    # Transform origin (0,0) relative to box center (cx, cy) into box local frame
    ox = -cx * c - (-cy) * s
    oy = -cx * s + (-cy) * c
    # Transform ray direction (dx, dy) into box local frame
    rdx = dx * c - dy * s
    rdy = dx * s + dy * c

    t_min, t_max = 0.0, 1e9
    for o, d, h in ((ox, rdx, lx), (oy, rdy, ly)):
        if abs(d) < 1e-8:
            if abs(o) > h:
                return None
        else:
            t1 = (-h - o) / d
            t2 = (h - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
    return t_min if t_min > 0.0 else None


def _gt_allo_boundary_map_and_rays(
    walls: list[dict], spec: PolarGridSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact GT allocentric polar boundary map, visible ray distances, and free-space mask.

    Returns:
      - gt_occ: (n_r, n_ang) binary map of true boundary surfaces (within 1 radial bin).
      - gt_rays: (n_ang,) exact nearest wall distance along each compass ray (NaN if open).
      - gt_free: (n_r, n_ang) binary map of guaranteed open navigable cells (strictly
        in front of any wall, or on open rays, at least 10 cm clear of all wall geometry).
    """
    r_c = spec.r_centers
    ang_c = spec.ang_centers
    gt_occ = np.zeros((spec.n_r, spec.n_ang), dtype=np.float32)
    gt_free = np.ones((spec.n_r, spec.n_ang), dtype=np.float32)
    gt_rays = np.full(spec.n_ang, np.nan, dtype=np.float32)

    # 1) Exact nearest ray hits
    for k, phi in enumerate(ang_c):
        dx = math.sin(float(phi))
        dy = math.cos(float(phi))
        best_t = None
        for w in walls:
            t = _gt_ray_distance_to_obb(
                dx, dy, w["center"][0], w["center"][1], w["size_xy"][0], w["size_xy"][1], w["yaw_rad"]
            )
            if t is not None and spec.r_min_m <= t <= spec.r_max_m:
                if best_t is None or t < best_t:
                    best_t = t
        if best_t is not None:
            gt_rays[k] = best_t

    # 2) Exact point-to-OBB distance for every polar cell center
    for i, r in enumerate(r_c):
        for k, phi in enumerate(ang_c):
            px = float(r) * math.sin(float(phi))
            py = float(r) * math.cos(float(phi))
            min_d = 1e9
            for w in walls:
                cx, cy = w["center"]
                lx, ly = w["size_xy"]
                yaw = w["yaw_rad"]
                c, s = math.cos(-yaw), math.sin(-yaw)
                rx = (px - cx) * c - (py - cy) * s
                ry = (px - cx) * s + (py - cy) * c
                qx = max(abs(rx) - lx, 0.0)
                qy = max(abs(ry) - ly, 0.0)
                d = math.hypot(qx, qy)
                if d < min_d:
                    min_d = d
            # Boundary cell if within 5.5 cm of wall surface (matching 5 cm radial bin)
            if min_d <= 0.055:
                gt_occ[i, k] = 1.0
            # Strictly free space if at least 9 cm clear of every wall AND in front of nearest hit
            if min_d <= 0.09 or (not math.isnan(float(gt_rays[k])) and r >= gt_rays[k] - 0.04):
                gt_free[i, k] = 0.0

    return gt_occ, gt_rays, gt_free


def _rasterize_aabb_clusters_to_polar(
    world_pts_list: list[np.ndarray], spec: PolarGridSpec
) -> np.ndarray:
    """WorldState v2 baseline: cluster 3D world points into axis-aligned boxes (AABBs),
    then project those AABBs onto the allocentric polar grid for apples-to-apples scoring.
    """
    if not world_pts_list:
        return np.zeros((spec.n_r, spec.n_ang), dtype=np.float32)
    pts_all = np.concatenate(world_pts_list, axis=0)
    if len(pts_all) < 25:
        return np.zeros((spec.n_r, spec.n_ang), dtype=np.float32)

    # Subsample slightly if huge so 3D clustering matches WorldState v2 speed
    if len(pts_all) > 6000:
        pts_all = pts_all[:: len(pts_all) // 6000]

    pts_3d = np.concatenate([pts_all, np.full((len(pts_all), 1), 0.12, dtype=np.float32)], axis=1)
    clusters = _connected_components_3d(pts_3d, voxel_m=0.04, min_pts=30)

    aabbs = []
    for idx_arr in clusters:
        c_pts = pts_all[idx_arr]
        x_lo, x_hi = float(np.percentile(c_pts[:, 0], 4)), float(np.percentile(c_pts[:, 0], 96))
        y_lo, y_hi = float(np.percentile(c_pts[:, 1], 4)), float(np.percentile(c_pts[:, 1], 96))
        aabbs.append((x_lo, x_hi, y_lo, y_hi))

    occ = np.zeros((spec.n_r, spec.n_ang), dtype=np.float32)
    for i, r in enumerate(spec.r_centers):
        for k, phi in enumerate(spec.ang_centers):
            px = float(r) * math.sin(float(phi))
            py = float(r) * math.cos(float(phi))
            for x_lo, x_hi, y_lo, y_hi in aabbs:
                if (x_lo - 0.03) <= px <= (x_hi + 0.03) and (y_lo - 0.03) <= py <= (y_hi + 0.03):
                    occ[i, k] = 1.0
                    break
    return occ


def _score_binary_map(pred_bin: np.ndarray, gt_occ: np.ndarray, gt_free: np.ndarray) -> dict[str, float]:
    """Compute F1, IoU, and free-space false occupancy rate."""
    p = pred_bin > 0.5
    g = gt_occ > 0.5
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & (~g)))
    fn = int(np.sum((~p) & g))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-8, prec + rec)
    iou = tp / max(1, tp + fp + fn)
    free_cells = int(np.sum(gt_free > 0.5))
    false_occ = float(np.sum(p & (gt_free > 0.5))) / max(1, free_cells)
    return {"f1": f1, "iou": iou, "free_false_occ": false_occ}


def _ray_error_cm(pred_rays: np.ndarray, gt_rays: np.ndarray) -> float | None:
    """Median absolute radial distance error (cm) on rays where GT has a visible boundary."""
    valid = (~np.isnan(gt_rays)) & (~np.isnan(pred_rays))
    if not np.any(valid):
        return None
    return float(np.median(np.abs(pred_rays[valid] - gt_rays[valid])) * 100.0)


def _save_diagnostic_figure(
    out_png: Path,
    sample_data: dict,
    summary: dict,
) -> None:
    """Render a clean 2x3 scientific figure for Step 1."""
    spec: PolarGridSpec = sample_data["spec"]
    theta_edges = np.linspace(-math.pi, math.pi, spec.n_ang + 1)
    r_edges = np.linspace(
        spec.r_min_m - 0.025, spec.r_max_m + 0.025, spec.n_r + 1
    )

    fig = plt.figure(figsize=(15.5, 9.2), dpi=140)

    # Row 1: Sample scene (RGB, GT Allo, BBB Step 1 Allo BVCs, WS2 AABB Baseline)
    ax1 = fig.add_subplot(2, 4, 1)
    ax1.imshow(sample_data["rgb"])
    ax1.set_title("MuJoCo Stereo Left View\n(HD = 0° North, FOV 56°)", fontsize=10)
    ax1.axis("off")

    for col_idx, (key, title, cmap) in enumerate([
        ("gt_occ", "Ground-Truth 360° Arena\n(Allocentric Polar)", "Greens"),
        ("bvc_act", "Step 1: Allocentric BVCs\n(PW -> RSC -> BVCs)", "viridis"),
        ("ws2_occ", "Baseline: WorldState v2\n(Axis-Aligned 3D Boxes)", "Oranges"),
    ], start=2):
        ax = fig.add_subplot(2, 4, col_idx, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.pcolormesh(theta_edges, r_edges, sample_data[key], cmap=cmap, vmin=0.0, vmax=1.0, shading="auto")
        ax.set_title(title, fontsize=10, pad=12)
        ax.set_yticks([0.4, 0.8, 1.2])
        ax.tick_params(labelsize=8)

    # Row 2 Col 1-2: Top-Down Novel Heading Recall (BVCs -> RSC -> PW vs GT Egocentric)
    q_deg = math.degrees(sample_data["query_hd"])
    ax5 = fig.add_subplot(2, 4, 5, projection="polar")
    ax5.set_theta_zero_location("N")
    ax5.set_theta_direction(-1)
    ax5.pcolormesh(theta_edges, r_edges, sample_data["gt_ego_q"], cmap="Greens", vmin=0.0, vmax=1.0, shading="auto")
    ax5.set_title(f"GT Egocentric View\nat Novel HD = {q_deg:+.0f}°", fontsize=10, pad=12)
    ax5.set_yticks([0.4, 0.8, 1.2])
    ax5.tick_params(labelsize=8)

    ax6 = fig.add_subplot(2, 4, 6, projection="polar")
    ax6.set_theta_zero_location("N")
    ax6.set_theta_direction(-1)
    ax6.pcolormesh(theta_edges, r_edges, sample_data["pw_td_q"], cmap="plasma", vmin=0.0, vmax=1.0, shading="auto")
    ax6.set_title(f"Step 1 Top-Down Recall\nBVCs -> RSC -> PW ({q_deg:+.0f}°)", fontsize=10, pad=12)
    ax6.set_yticks([0.4, 0.8, 1.2])
    ax6.tick_params(labelsize=8)

    # Row 2 Col 3-4: Quantitative Bar Charts across all episodes
    ax7 = fig.add_subplot(2, 4, 7)
    names = ["Ego Only", "WS2 AABB", "Step 1\nPW-RSC-BVC"]
    keys = ["ego_only_baseline", "ws2_aabb_baseline", "bbb_step1_pw_rsc_bvc"]
    colors = ["#707b8c", "#e68a2e", "#10b981"]
    x = np.arange(len(names))
    w = 0.34
    allo_f1 = [summary[k]["allo_360_f1_pct"] for k in keys]
    td_f1 = [summary[k]["novel_heading_recall_f1_pct"] for k in keys]
    ax7.bar(x - w / 2, allo_f1, w, label="Allo 360° F1 (%)", color=colors, alpha=0.95)
    ax7.bar(x + w / 2, td_f1, w, label="Top-Down Recall F1 (%)", color=colors, alpha=0.55, hatch="//", edgecolor="black")
    ax7.set_xticks(x)
    ax7.set_xticklabels(names, fontsize=9)
    ax7.set_ylim(0, 105)
    ax7.set_ylabel("F1 Score (% — higher)")
    ax7.set_title("360° Map & Top-Down Recall", fontsize=10)
    ax7.grid(axis="y", alpha=0.3)
    ax7.legend(fontsize=8, loc="upper left")

    ax8 = fig.add_subplot(2, 4, 8)
    false_occ = [summary[k]["free_space_false_occ_pct"] for k in keys]
    bars = ax8.bar(names, false_occ, color=colors, width=0.52)
    for b, val in zip(bars, false_occ):
        ax8.text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax8.set_ylim(0, max(25.0, max(false_occ) * 1.25))
    ax8.set_ylabel("False Occupancy in Open Space (% — lower)")
    ax8.set_title("L-Corner / Diagonal Free-Space Preservation", fontsize=10)
    ax8.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Byrne, Becker & Burgess (2007) Step 1: PW <-> RSC(HD) <-> BVCs on 360° MuJoCo Stereo RGB",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_benchmark(seed: int = 7, episodes: int = 24) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    spec = PolarGridSpec(n_r=24, n_ang=36, r_min_m=0.15, r_max_m=1.35, sigma_r_m=0.030, sigma_ang_deg=5.0, fov_deg=56.0)

    # 12 panoramic scan headings (every 30 degrees) + 4 held-out novel query headings (offset by 15 degrees!)
    scan_headings = [wrap_pi(math.radians(deg)) for deg in range(0, 360, 30)]
    novel_headings = [wrap_pi(math.radians(deg)) for deg in (15, 105, 195, 285)]

    per_sys = {
        k: {"allo_f1": [], "allo_iou": [], "free_false": [], "td_f1": [], "td_ray_cm": [], "rot_drift_cm": []}
        for k in ("ego_only_baseline", "ws2_aabb_baseline", "bbb_step1_pw_rsc_bvc")
    }
    sample_vis: dict = {}

    for ep in range(episodes):
        walls = _sample_scene_walls(rng)
        xml = _build_arena_xml(walls)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

        gt_occ, gt_rays, gt_free = _gt_allo_boundary_map_and_rays(walls, spec)

        bbb = BBBEgoAlloStep1(spec=spec, write_alpha=0.65)
        ego_pw = ParietalWindow(spec=spec)
        ws2_world_pts: list[np.ndarray] = []

        # Track stability of a fixed visible allocentric ray across overlapping views
        first_seen_rays: dict[int, list[float]] = {}
        sample_rgb = None

        for idx, hd in enumerate(scan_headings):
            _set_head_direction(model, data, hd)
            renderer.update_scene(data, camera="left_cam")
            l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam")
            r_rgb = renderer.render().copy()
            if idx == 0:
                sample_rgb = l_rgb

            pts_ego = _stereo_rgb_to_ego_boundary_points(l_rgb, r_rgb)

            # 1) Step 1 BBB: PW -> RSC(HD) -> BVCs
            out = bbb.observe(pts_ego, hd)

            # Record ray distance stability in BVCs across overlapping views
            bvc_rays_now = bbb.extract_ray_distances(out["bvc"], thresh=0.35)
            for k in np.nonzero(out["allo_fov"] > 0.6)[0]:
                if not math.isnan(float(bvc_rays_now[k])):
                    first_seen_rays.setdefault(int(k), []).append(float(bvc_rays_now[k]))

            # 2) Ego-only baseline: only remembers the last frame's PW
            ego_pw.encode_egocentric_points(pts_ego)

            # 3) WorldState v2 baseline: project ego points into world XY and cluster AABBs
            if len(pts_ego) > 0:
                c, s = math.cos(hd), math.sin(hd)
                # right = (cos(hd), -sin(hd)), fwd = (sin(hd), cos(hd))
                wx = pts_ego[:, 0] * c + pts_ego[:, 1] * s
                wy = -pts_ego[:, 0] * s + pts_ego[:, 1] * c
                ws2_world_pts.append(np.stack([wx, wy], axis=-1))

        # --- Score Allocentric 360-degree Map ---
        bvc_bin = (bbb.bvc.activity >= 0.48).astype(np.float32)
        ws2_occ = _rasterize_aabb_clusters_to_polar(ws2_world_pts, spec)
        # Ego-only has only the last frame's FOV rotated by last heading
        ego_last_allo = bbb.rsc.ego_to_allo(ego_pw.activity, bbb.hd.encode(scan_headings[-1]))
        ego_bin = (ego_last_allo >= 0.35).astype(np.float32)

        for sys_name, pred_map in (
            ("ego_only_baseline", ego_bin),
            ("ws2_aabb_baseline", ws2_occ),
            ("bbb_step1_pw_rsc_bvc", bvc_bin),
        ):
            sc = _score_binary_map(pred_map, gt_occ, gt_free)
            per_sys[sys_name]["allo_f1"].append(sc["f1"])
            per_sys[sys_name]["allo_iou"].append(sc["iou"])
            per_sys[sys_name]["free_false"].append(sc["free_false_occ"])

        # Rotation stability across overlapping views (cm)
        stds = [statistics.pstdev(vs) * 100.0 for vs in first_seen_rays.values() if len(vs) >= 2]
        if stds:
            per_sys["bbb_step1_pw_rsc_bvc"]["rot_drift_cm"].append(statistics.median(stds))

        # --- Score Top-Down Egocentric Recall at 4 Held-Out Novel Headings (Vision OFF!) ---
        for q_idx, q_hd in enumerate(novel_headings):
            # Exact GT egocentric map at novel heading q_hd = exact RSC rotation of GT allocentric map
            # using exact nearest integer/sub-bin shift via sharp delta HD vector:
            hd_q = bbb.hd.encode(q_hd)
            # Build exact GT egocentric map by directly transforming walls into heading q_hd
            q_walls = []
            c, s = math.cos(q_hd), math.sin(q_hd)
            for w in walls:
                wx, wy = w["center"]
                # ego_right = wx*cos(hd) - wy*sin(hd), ego_fwd = wx*sin(hd) + wy*cos(hd)
                er = wx * c - wy * s
                ef = wx * s + wy * c
                q_walls.append({"center": (er, ef), "size_xy": w["size_xy"], "yaw_rad": w["yaw_rad"] + q_hd})
            gt_ego_occ, gt_ego_rays, gt_ego_free = _gt_allo_boundary_map_and_rays(q_walls, spec)

            # 1) BBB Step 1 top-down recall: BVCs -> RSC(q_hd) -> PW
            pw_td = bbb.recall_egocentric(q_hd)
            pw_td_bin = (pw_td >= 0.48).astype(np.float32)
            sc_bbb = _score_binary_map(pw_td_bin, gt_ego_occ, gt_ego_free)
            per_sys["bbb_step1_pw_rsc_bvc"]["td_f1"].append(sc_bbb["f1"])
            err_bbb = _ray_error_cm(bbb.extract_ray_distances(pw_td, thresh=0.48), gt_ego_rays)
            if err_bbb is not None:
                per_sys["bbb_step1_pw_rsc_bvc"]["td_ray_cm"].append(err_bbb)

            # 2) WS2 AABB top-down projection at q_hd
            ws2_td = bbb.rsc.allo_to_ego(ws2_occ, hd_q)
            ws2_td_bin = (ws2_td >= 0.35).astype(np.float32)
            sc_ws2 = _score_binary_map(ws2_td_bin, gt_ego_occ, gt_ego_free)
            per_sys["ws2_aabb_baseline"]["td_f1"].append(sc_ws2["f1"])
            err_ws2 = _ray_error_cm(bbb.extract_ray_distances(ws2_td, thresh=0.35), gt_ego_rays)
            if err_ws2 is not None:
                per_sys["ws2_aabb_baseline"]["td_ray_cm"].append(err_ws2)

            # 3) Ego-only baseline (cannot recall out-of-view headings; uses last PW)
            ego_bin_q = (ego_pw.activity >= 0.35).astype(np.float32)
            sc_ego = _score_binary_map(ego_bin_q, gt_ego_occ, gt_ego_free)
            per_sys["ego_only_baseline"]["td_f1"].append(sc_ego["f1"])
            err_ego = _ray_error_cm(bbb.extract_ray_distances(ego_pw.activity, thresh=0.35), gt_ego_rays)
            if err_ego is not None:
                per_sys["ego_only_baseline"]["td_ray_cm"].append(err_ego)

            if ep == 0 and q_idx == 1:
                sample_vis = {
                    "spec": spec,
                    "rgb": sample_rgb,
                    "gt_occ": gt_occ,
                    "bvc_act": bbb.bvc.activity.copy(),
                    "ws2_occ": ws2_occ.copy(),
                    "query_hd": q_hd,
                    "gt_ego_q": gt_ego_occ,
                    "pw_td_q": pw_td.copy(),
                }

        renderer.close()

    summary = {}
    for sys_name, m in per_sys.items():
        summary[sys_name] = {
            "allo_360_f1_pct": round(100.0 * statistics.mean(m["allo_f1"]), 2),
            "allo_360_iou_pct": round(100.0 * statistics.mean(m["allo_iou"]), 2),
            "novel_heading_recall_f1_pct": round(100.0 * statistics.mean(m["td_f1"]), 2),
            "novel_heading_ray_err_cm": round(statistics.median(m["td_ray_cm"]), 2) if m["td_ray_cm"] else None,
            "free_space_false_occ_pct": round(100.0 * statistics.mean(m["free_false"]), 2),
            "rotation_stability_cm": round(statistics.median(m["rot_drift_cm"]), 2) if m["rot_drift_cm"] else None,
        }

    report = {
        "experiment": "bbb_step1_pw_rsc_bvc",
        "simulator": "mujoco",
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "episodes": episodes,
        "scan_views_per_episode": len(scan_headings),
        "novel_query_headings_per_episode": len(novel_headings),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": summary,
    }
    return report, sample_vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--out", type=str, default="spatial_memory/results/bbb-step1-pw-rsc-bvc.json")
    ap.add_argument("--png", type=str, default="spatial_memory/results/bbb-step1-pw-rsc-bvc.png")
    args = ap.parse_args()

    report, sample_vis = run_benchmark(seed=args.seed, episodes=args.episodes)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    _save_diagnostic_figure(Path(args.png), sample_vis, report["results"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
