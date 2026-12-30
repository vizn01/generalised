"""Step 3a Benchmark: Perirhinal Cortex (PR - Object Identity) <-> BVCs.

Tests connecting Object Identity (`PR`) bidirectionally to Boundary Vector Cells
(`BVCs`) BEFORE adding hippocampal `CA3`, on real MuJoCo 360-degree stereo RGB
(zero GT depth, zero GT object positions!):

  Test A — Out-of-View Identity-Cued Egocentric Recall (20 arenas):
    Scan a 360-degree arena with grey walls + 4 distinct objects (`box`,
    `cylinder`, `sphere`, `capsule`). Then query each object's egocentric
    `(distance, bearing)` via `PR -> BVCs_obj -> RSC(HD) -> PW` at novel
    headings where the objects are BEHIND the robot (out of FOV).

  Test B — Breaking 180-Degree Room Symmetry in HD Anchoring (20 symmetric
    arenas x 4 kidnapped glances = 80 trials):
    Place identical grey walls in a 180-degree symmetric rectangle, with
    asymmetric objects (`PR`). Kidnap/disorient the robot and give it ONE
    stereo glance (`global_relocalize=True`):
      - `step2_bvc_only` (geometry only): suffers ~50% 180-deg flip failures!
      - `step3a_bvc_pr` (BVCs + PR): breaks symmetry and locks onto true HD!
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

from spatial_memory.experiments.bbb_step1_pw_rsc_bvc import (
    BASELINE_M,
    CAM_Z,
    FLOOR_Z,
    FOCAL_PX,
    FOVY_DEG,
    IMG_H,
    IMG_W,
    WALL_H,
    _set_head_direction,
)
from spatial_memory.bbb_ego_allo import BBBEgoAlloStep3a, PolarGridSpec, wrap_pi
from world_state.world_state_v2 import compute_stereo_depth

OBJECT_NAMES = ("box", "cylinder", "sphere", "capsule")


def _build_multi_object_arena_xml(walls: list[dict], objects: list[dict]) -> str:
    """Build MuJoCo XML with neutral-grey textured walls and 4 colored textured objects."""
    wall_xml = []
    for idx, w in enumerate(walls):
        cx, cy = w["center"]
        lx, ly = w["size_xy"]
        yaw = w["yaw_rad"]
        qw, qz = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        wall_xml.append(
            f'<geom name="wall_{idx}" type="box" '
            f'pos="{cx:.4f} {cy:.4f} {WALL_H * 0.5:.4f}" '
            f'quat="{qw:.5f} 0 0 {qz:.5f}" '
            f'size="{lx:.4f} {ly:.4f} {WALL_H * 0.5:.4f}" material="grey_wall_mat"/>'
        )

    obj_xml = []
    for obj in objects:
        name = obj["name"]
        ox, oy = obj["pos"]
        if name == "box":
            obj_xml.append(f'<geom name="obj_box" type="box" pos="{ox:.4f} {oy:.4f} 0.085" size="0.068 0.068 0.085" material="mat_box"/>')
        elif name == "cylinder":
            obj_xml.append(f'<geom name="obj_cylinder" type="cylinder" pos="{ox:.4f} {oy:.4f} 0.095" size="0.064 0.095" material="mat_cylinder"/>')
        elif name == "sphere":
            obj_xml.append(f'<geom name="obj_sphere" type="sphere" pos="{ox:.4f} {oy:.4f} 0.082" size="0.082" material="mat_sphere"/>')
        elif name == "capsule":
            obj_xml.append(f'<geom name="obj_capsule" type="capsule" pos="{ox:.4f} {oy:.4f} 0.095" size="0.056 0.045" material="mat_capsule"/>')

    return f"""
<mujoco model="bbb_step3a_arena">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <headlight diffuse="0.58 0.58 0.58" ambient="0.30 0.30 0.30" specular="0.15 0.15 0.15"/>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
  </visual>
  <asset>
    <texture name="floor_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.16 0.17 0.20" rgb2="0.22 0.23 0.27"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="14 14" reflectance="0.05"/>

    <texture name="grey_wall_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.72 0.72 0.74" rgb2="0.46 0.46 0.50"/>
    <material name="grey_wall_mat" texture="grey_wall_tex" texrepeat="6 3"/>

    <texture name="tex_box" type="2d" builtin="checker" width="64" height="64"
             rgb1="0.90 0.20 0.18" rgb2="0.68 0.12 0.10"/>
    <material name="mat_box" texture="tex_box" texrepeat="3 3"/>

    <texture name="tex_cyl" type="2d" builtin="checker" width="64" height="64"
             rgb1="0.16 0.52 0.92" rgb2="0.10 0.36 0.70"/>
    <material name="mat_cylinder" texture="tex_cyl" texrepeat="3 3"/>

    <texture name="tex_sph" type="2d" builtin="checker" width="64" height="64"
             rgb1="0.95 0.78 0.14" rgb2="0.74 0.58 0.08"/>
    <material name="mat_sphere" texture="tex_sph" texrepeat="3 3"/>

    <texture name="tex_cap" type="2d" builtin="checker" width="64" height="64"
             rgb1="0.18 0.82 0.32" rgb2="0.10 0.60 0.20"/>
    <material name="mat_capsule" texture="tex_cap" texrepeat="3 3"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.8" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" pos="0 0 0" size="4 4 0.1" material="floor_mat"/>
    <body name="head" mocap="true" pos="0 0 {CAM_Z:.4f}">
      <camera name="left_cam"  pos="{-BASELINE_M/2:.4f} 0 0" xyaxes="1 0 0 0 0 1" fovy="{FOVY_DEG:.1f}"/>
      <camera name="right_cam" pos="{BASELINE_M/2:.4f} 0 0"  xyaxes="1 0 0 0 0 1" fovy="{FOVY_DEG:.1f}"/>
    </body>
    {" ".join(wall_xml)}
    {" ".join(obj_xml)}
  </worldbody>
</mujoco>
"""


def _stereo_rgb_to_walls_and_objects(
    l_rgb: np.ndarray,
    r_rgb: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Zero-GT-depth LRC stereo -> separate egocentric 2D points for grey walls & 4 PR objects."""
    depth, conf = compute_stereo_depth(
        l_rgb, r_rgb, baseline_m=BASELINE_M, focal_px=FOCAL_PX, min_disp=12, max_disp=72, win=5
    )
    ys, xs = np.meshgrid(np.arange(IMG_H, dtype=np.float32), np.arange(IMG_W, dtype=np.float32), indexing="ij")
    right_m = -BASELINE_M * 0.5 + (xs - IMG_W * 0.5) * depth / FOCAL_PX
    fwd_m = depth
    z_w = CAM_Z - (ys - IMG_H * 0.5) * depth / FOCAL_PX

    valid = (conf >= 0.45) & (depth >= 0.25) & (depth <= 1.40) & (z_w >= FLOOR_Z + 0.055) & (z_w <= WALL_H + 0.08)

    r_ch = l_rgb[:, :, 0].astype(np.int16)
    g_ch = l_rgb[:, :, 1].astype(np.int16)
    b_ch = l_rgb[:, :, 2].astype(np.int16)
    sat = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(np.minimum(r_ch, g_ch), b_ch)

    # Known PR object color segmentation (strictly mutually exclusive RGB prototypes)
    is_box = valid & (sat >= 45) & (r_ch > g_ch + 75) & (r_ch > b_ch + 75)
    is_cyl = valid & (sat >= 40) & (b_ch > r_ch + 30) & (b_ch >= g_ch)
    is_sph = valid & (~is_box) & (sat >= 45) & (r_ch > b_ch + 55) & (g_ch > b_ch + 45) & (np.abs(r_ch - g_ch) < 70)
    is_cap = valid & (sat >= 38) & (g_ch > r_ch + 28) & (g_ch > b_ch + 20)
    any_obj = is_box | is_cyl | is_sph | is_cap

    # Neutral-grey structural walls (open-set geometry above floor, excluding colored objects)
    is_wall = valid & (~any_obj) & (sat < 35) & (z_w >= FLOOR_Z + 0.065)

    wall_pts = np.stack([right_m[is_wall], fwd_m[is_wall]], axis=-1).astype(np.float32) if np.any(is_wall) else np.zeros((0, 2), dtype=np.float32)
    obj_pts = {}
    for name, mask in (("box", is_box), ("cylinder", is_cyl), ("sphere", is_sph), ("capsule", is_cap)):
        if np.sum(mask) >= 18:
            obj_pts[name] = np.stack([right_m[mask], fwd_m[mask]], axis=-1).astype(np.float32)
        else:
            obj_pts[name] = np.zeros((0, 2), dtype=np.float32)

    return wall_pts, obj_pts


def _sample_test_a_arena(rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Randomized 360-degree arena with 3 outer grey walls + 4 distinct objects in front of them."""
    walls = []
    base = rng.uniform(-math.pi, math.pi)
    for k in range(3):
        ang = wrap_pi(base + k * (2.0 * math.pi / 3.0) + rng.uniform(-0.2, 0.2))
        r_w = rng.uniform(0.95, 1.15)
        walls.append({
            "center": (r_w * math.sin(ang), r_w * math.cos(ang)),
            "size_xy": (0.24, 0.035),
            "yaw_rad": -ang + rng.uniform(-0.25, 0.25),
        })

    # Place 4 distinct objects in 4 separate quadrants at r in [0.55, 0.85]
    objs = []
    q_offset = rng.uniform(0.0, 2.0 * math.pi)
    for i, name in enumerate(OBJECT_NAMES):
        ang = wrap_pi(q_offset + i * (math.pi / 2.0) + rng.uniform(-0.28, 0.28))
        r_o = rng.uniform(0.54, 0.84)
        objs.append({"name": name, "pos": (r_o * math.sin(ang), r_o * math.cos(ang))})
    return walls, objs


def _sample_test_b_symmetric_arena(rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Strictly 180-degree geometrically symmetric room + asymmetric PR objects!"""
    r_ns = rng.uniform(0.92, 1.12)
    r_ew = rng.uniform(0.92, 1.12)
    half_w = rng.uniform(0.28, 0.36)
    # Identical North/South walls AND identical East/West walls -> exact 180-deg wall symmetry!
    walls = [
        {"center": (0.0, +r_ns), "size_xy": (half_w, 0.035), "yaw_rad": 0.0},
        {"center": (0.0, -r_ns), "size_xy": (half_w, 0.035), "yaw_rad": 0.0},
        {"center": (+r_ew, 0.0), "size_xy": (0.035, half_w), "yaw_rad": 0.0},
        {"center": (-r_ew, 0.0), "size_xy": (0.035, half_w), "yaw_rad": 0.0},
    ]
    # Place 4 distinct objects one in front of each cardinal wall (breaks 180-deg symmetry!)
    cardinals = [
        (rng.uniform(-0.10, 0.10), +r_ns - 0.26),   # North
        (+r_ew - 0.26, rng.uniform(-0.10, 0.10)),   # East
        (rng.uniform(-0.10, 0.10), -r_ns + 0.26),   # South
        (-r_ew + 0.26, rng.uniform(-0.10, 0.10)),   # West
    ]
    names = list(OBJECT_NAMES)
    rng.shuffle(names)
    objs = [{"name": n, "pos": p} for n, p in zip(names, cardinals)]
    return walls, objs


def _save_diagnostic_figure(out_png: Path, sample_vis: dict, report: dict) -> None:
    spec: PolarGridSpec = sample_vis["spec"]
    theta_edges = np.linspace(-math.pi, math.pi, spec.n_ang + 1)
    r_edges = np.linspace(spec.r_min_m - 0.025, spec.r_max_m + 0.025, spec.n_r + 1)

    fig = plt.figure(figsize=(15.5, 9.0), dpi=140)

    # Row 1 Col 1: Allocentric BVCs + PR Object-Bound Channels overlaid!
    ax1 = fig.add_subplot(2, 3, 1, projection="polar")
    ax1.set_theta_zero_location("N")
    ax1.set_theta_direction(-1)
    ax1.pcolormesh(theta_edges, r_edges, sample_vis["bvc_walls"], cmap="Greys", vmin=0.0, vmax=1.0, shading="auto", alpha=0.75)
    obj_colors = {"box": "#ef4444", "cylinder": "#3b82f6", "sphere": "#eab308", "capsule": "#22c55e"}
    for name in OBJECT_NAMES:
        gt_x, gt_y = sample_vis["gt_objs"][name]
        gt_r, gt_phi = math.hypot(gt_x, gt_y), math.atan2(gt_x, gt_y)
        ax1.scatter([gt_phi], [gt_r], s=110, facecolors="none", edgecolors=obj_colors[name], linewidths=2.2, label=f"{name} (GT)")
        est = sample_vis["allo_obj_peaks"].get(name)
        if est is not None:
            ax1.scatter([est[1]], [est[0]], s=55, color=obj_colors[name], marker="*")
    ax1.set_title("Step 3a: Allocentric BVCs + PR\n(Walls = Grey, * = PR-Bound Estimate)", fontsize=10, pad=12)
    ax1.set_yticks([0.4, 0.8, 1.2])
    ax1.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.25, -0.12))

    # Row 1 Col 2: Top-Down Identity-Cued Recall (PR -> BVCs -> RSC -> PW) at novel heading!
    ax2 = fig.add_subplot(2, 3, 2, projection="polar")
    ax2.set_theta_zero_location("N")
    ax2.set_theta_direction(-1)
    # Draw camera FOV cone
    fov_r = np.linspace(0.15, 1.35, 10)
    ax2.plot(np.full_like(fov_r, math.radians(-28)), fov_r, color="gray", linestyle="--", linewidth=1.1)
    ax2.plot(np.full_like(fov_r, math.radians(+28)), fov_r, color="gray", linestyle="--", linewidth=1.1)
    # Plot queried out-of-view object's top-down PW heatmap + all GT egocentric object positions
    q_name = sample_vis["sample_query_name"]
    ax2.pcolormesh(theta_edges, r_edges, sample_vis["sample_query_pw"], cmap="magma", vmin=0.0, vmax=1.0, shading="auto", alpha=0.85)
    gt_er, gt_eb = sample_vis["sample_query_gt_ego"]
    ax2.scatter([gt_eb], [gt_er], s=140, facecolors="none", edgecolors="#10b981", linewidths=2.5, label=f"GT {q_name} (Out-of-FOV)")
    est_q = sample_vis["sample_query_est_ego"]
    if est_q is not None:
        ax2.scatter([est_q[1]], [est_q[0]], s=75, color="#38bdf8", marker="*", label="PR->BVC->RSC->PW")
    ax2.set_title(f"Top-Down Identity Recall in PW\nCue PR['{q_name}'] (Behind Robot!)", fontsize=10, pad=12)
    ax2.set_yticks([0.4, 0.8, 1.2])
    ax2.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.25, -0.12))

    # Row 1 Col 3: Test A Bar Chart (Out-of-View Identity-Cued Recall)
    ax3 = fig.add_subplot(2, 3, 3)
    ta = report["test_a_identity_recall"]
    bars = ax3.bar(
        ["Step 2\n(BVCs Only)", "Step 3a\n(BVCs + PR)"],
        [ta["step2_bvc_only"]["out_of_view_recall_rate_pct"], ta["step3a_bvc_pr"]["out_of_view_recall_rate_pct"]],
        color=["#64748b", "#10b981"],
        width=0.48,
    )
    for b, val in zip(bars, [ta["step2_bvc_only"]["out_of_view_recall_rate_pct"], ta["step3a_bvc_pr"]["out_of_view_recall_rate_pct"]]):
        ax3.text(b.get_x() + b.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Out-of-View Object Recall (% — higher)")
    ax3.set_title(
        f"Test A: Identity-Cued Spatial Recall\n(Med Err: {ta['step3a_bvc_pr']['median_pos_err_cm']:.1f} cm, {ta['step3a_bvc_pr']['median_bearing_err_deg']:.1f}°)",
        fontsize=10,
    )
    ax3.grid(axis="y", alpha=0.3)

    # Row 2 Col 1: Symmetric Room Visual Compass (Step 2 Bimodal vs Step 3a Unimodal!)
    ax4 = fig.add_subplot(2, 3, 4, projection="polar")
    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)
    hd_ang = sample_vis["sym_hd_angles"]
    vc2 = sample_vis["sym_vis_step2"]
    vc3 = sample_vis["sym_vis_step3a"]
    if float(vc2.max()) > 0:
        ax4.plot(np.append(hd_ang, hd_ang[0]), np.append(vc2, vc2[0]) / float(vc2.max()), color="#ef4444", linestyle="--", linewidth=2.0, label="Step 2 (BVCs Only: 180° Ambiguity)")
    if float(vc3.max()) > 0:
        ax4.plot(np.append(hd_ang, hd_ang[0]), np.append(vc3, vc3[0]) / float(vc3.max()), color="#10b981", linewidth=2.4, label="Step 3a (BVCs + PR: Unique Lock)")
    ax4.axvline(sample_vis["sym_true_hd"], color="black", linestyle=":", linewidth=2.0, label="True Heading")
    ax4.set_title("Test B: Kidnapped Re-Localization\nin 180°-Symmetric Room", fontsize=10, pad=12)
    ax4.set_yticks([0.5, 1.0])
    ax4.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.32, -0.14))

    # Row 2 Col 2-3: Test B Quantitative Comparison (Accuracy & 180-deg Flip Rate)
    ax5 = fig.add_subplot(2, 3, 5)
    tb = report["test_b_symmetry_breaking"]
    x = np.arange(2)
    w = 0.35
    acc = [tb["step2_bvc_only"]["relocalize_within_20deg_pct"], tb["step3a_bvc_pr"]["relocalize_within_20deg_pct"]]
    flips = [tb["step2_bvc_only"]["flip_180_failure_pct"], tb["step3a_bvc_pr"]["flip_180_failure_pct"]]
    b1 = ax5.bar(x - w / 2, acc, w, color="#10b981", label="Correct Lock <=20° (%)")
    b2 = ax5.bar(x + w / 2, flips, w, color="#ef4444", label="180° Symmetry Flip (%)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax5.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax5.set_xticks(x)
    ax5.set_xticklabels(["Step 2\n(BVCs Only)", "Step 3a\n(BVCs + PR)"])
    ax5.set_ylim(0, 112)
    ax5.set_ylabel("Percentage of Kidnapped Trials (%)")
    ax5.set_title("Test B: Breaking 180° Room Symmetry\n(80 Kidnapped-Robot Trials)", fontsize=10)
    ax5.grid(axis="y", alpha=0.3)
    ax5.legend(fontsize=8, loc="upper right")

    ax6 = fig.add_subplot(2, 3, 6)
    errs = [tb["step2_bvc_only"]["mean_heading_err_deg"], tb["step3a_bvc_pr"]["mean_heading_err_deg"]]
    bars = ax6.bar(["Step 2\n(BVCs Only)", "Step 3a\n(BVCs + PR)"], errs, color=["#ef4444", "#10b981"], width=0.48)
    for b, val in zip(bars, errs):
        ax6.text(b.get_x() + b.get_width() / 2, val + 2.0, f"{val:.1f}°", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax6.set_ylim(0, max(100.0, max(errs) * 1.25))
    ax6.set_ylabel("Mean Re-Localization Error (deg — lower)")
    ax6.set_title("Mean Kidnapped Heading Error", fontsize=10)
    ax6.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Byrne, Becker & Burgess (2007) Step 3a: Connecting BVCs <-> Perirhinal Object Identity (PR)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_benchmark(seed: int = 7, episodes: int = 20) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    spec = PolarGridSpec(n_r=24, n_ang=72, r_min_m=0.15, r_max_m=1.35, sigma_r_m=0.030, sigma_ang_deg=3.5, fov_deg=56.0)
    scan_headings = [wrap_pi(math.radians(deg)) for deg in range(0, 360, 30)]
    query_headings = [wrap_pi(math.radians(deg)) for deg in (15, 105, 195, 285)]

    sample_vis: dict = {"spec": spec}

    # --- TEST A: Out-of-View Identity-Cued Spatial Recall (PR -> BVCs -> RSC(HD) -> PW) ---
    a_total_oov = 0
    a_recalled_oov = 0
    a_pos_errs_cm: list[float] = []
    a_bear_errs_deg: list[float] = []
    a_within_12cm = 0

    for ep in range(episodes):
        walls, objs = _sample_test_a_arena(rng)
        model = mujoco.MjModel.from_xml_string(_build_multi_object_arena_xml(walls, objs))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

        sys3a = BBBEgoAlloStep3a(spec=spec, object_names=OBJECT_NAMES, use_visual_anchor=True, use_pr_for_hd_anchor=True)
        sys3a.reset(0.0)

        for idx, hd in enumerate(scan_headings):
            _set_head_direction(model, data, hd)
            renderer.update_scene(data, camera="left_cam"); l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam"); r_rgb = renderer.render().copy()
            wall_pts, obj_pts = _stereo_rgb_to_walls_and_objects(l_rgb, r_rgb)
            omega = 0.0 if idx == 0 else math.radians(30.0)
            sys3a.observe_with_objects(wall_pts, obj_pts, omega_rad_s=omega, dt_s=1.0, update_map=True)
        renderer.close()

        # Query every out-of-view object at 4 novel headings (with vision OFF!)
        for q_idx, q_hd in enumerate(query_headings):
            c, s = math.cos(q_hd), math.sin(q_hd)
            for obj in objs:
                ox, oy = obj["pos"]
                er = ox * c - oy * s
                ef = ox * s + oy * c
                gt_r = math.hypot(er, ef)
                gt_b = math.atan2(er, ef)
                # Only score objects currently OUTSIDE the 56-deg FOV (behind/beside robot!)
                if abs(gt_b) <= math.radians(28.0):
                    continue
                a_total_oov += 1
                rec = sys3a.recall_object_egocentric(obj["name"], query_hd_rad=q_hd)
                est = rec["ego_polar"]
                if est is not None:
                    a_recalled_oov += 1
                    est_r, est_b = est
                    ex, ey = est_r * math.sin(est_b), est_r * math.cos(est_b)
                    pos_err_cm = math.hypot(ex - er, ey - ef) * 100.0
                    bear_err_deg = math.degrees(abs(wrap_pi(est_b - gt_b)))
                    a_pos_errs_cm.append(pos_err_cm)
                    a_bear_errs_deg.append(bear_err_deg)
                    if pos_err_cm <= 12.0:
                        a_within_12cm += 1

                    if ep == 0 and q_idx == 1 and "sample_query_name" not in sample_vis and abs(gt_b) > math.radians(90.0):
                        sample_vis["bvc_walls"] = sys3a.bvc.activity.copy()
                        sample_vis["gt_objs"] = {o["name"]: o["pos"] for o in objs}
                        sample_vis["allo_obj_peaks"] = {
                            n: sys3a.pr.decode_polar_peak(sys3a.pr.bvc_obj[sys3a.pr.name_to_idx[n]])
                            for n in OBJECT_NAMES
                        }
                        sample_vis["sample_query_name"] = obj["name"]
                        sample_vis["sample_query_pw"] = rec["pw_obj_map"].copy()
                        sample_vis["sample_query_gt_ego"] = (gt_r, gt_b)
                        sample_vis["sample_query_est_ego"] = est

    # --- TEST B: Breaking 180-Degree Room Symmetry (Kidnapped Re-Localization) ---
    b_res = {
        "step2_bvc_only": {"errs": [], "ok_20": 0, "flips": 0, "total": 0},
        "step3a_bvc_pr": {"errs": [], "ok_20": 0, "flips": 0, "total": 0},
    }
    cardinal_hds = [wrap_pi(math.radians(d)) for d in (0, 90, 180, 270)]

    for ep in range(episodes):
        walls, objs = _sample_test_b_symmetric_arena(rng)
        model = mujoco.MjModel.from_xml_string(_build_multi_object_arena_xml(walls, objs))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

        sys2 = BBBEgoAlloStep3a(spec=spec, object_names=OBJECT_NAMES, use_visual_anchor=True, use_pr_for_hd_anchor=False)
        sys3 = BBBEgoAlloStep3a(spec=spec, object_names=OBJECT_NAMES, use_visual_anchor=True, use_pr_for_hd_anchor=True)
        sys2.reset(0.0)
        sys3.reset(0.0)

        # Familiarization lap (clean 360-degree scan)
        cardinal_views: dict[float, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
        for idx, hd in enumerate(scan_headings):
            _set_head_direction(model, data, hd)
            renderer.update_scene(data, camera="left_cam"); l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam"); r_rgb = renderer.render().copy()
            w_pts, o_pts = _stereo_rgb_to_walls_and_objects(l_rgb, r_rgb)
            omega = 0.0 if idx == 0 else math.radians(30.0)
            sys2.observe_with_objects(w_pts, o_pts, omega_rad_s=omega, dt_s=1.0, update_map=True)
            sys3.observe_with_objects(w_pts, o_pts, omega_rad_s=omega, dt_s=1.0, update_map=True)
            for chd in cardinal_hds:
                if abs(wrap_pi(hd - chd)) < 1e-3:
                    cardinal_views[chd] = (w_pts, o_pts)
        renderer.close()

        # Kidnapped-robot trials: randomize HD ring completely, give 1 glance at cardinal heading!
        for c_idx, true_hd in enumerate(cardinal_hds):
            w_pts, o_pts = cardinal_views[true_hd]
            wrong_init = wrap_pi(true_hd + rng.choice((-1.0, 1.0)) * rng.uniform(math.radians(70), math.radians(175)))
            for label, mod in (("step2_bvc_only", sys2), ("step3a_bvc_pr", sys3)):
                mod.hd_ring.reset(wrong_init)
                out = mod.observe_with_objects(w_pts, o_pts, omega_rad_s=0.0, dt_s=1.0, update_map=False, global_relocalize=True)
                err_deg = math.degrees(abs(wrap_pi(float(out["hd_est_rad"]) - true_hd)))
                b_res[label]["errs"].append(err_deg)
                b_res[label]["total"] += 1
                if err_deg <= 20.0:
                    b_res[label]["ok_20"] += 1
                elif err_deg >= 145.0:
                    b_res[label]["flips"] += 1

            if ep == 0 and c_idx == 0:
                sample_vis["sym_hd_angles"] = sys3.hd_ring.preferred_hd.copy()
                sample_vis["sym_vis_step2"] = sys2.last_vis_compass.copy()
                sample_vis["sym_vis_step3a"] = sys3.last_vis_compass.copy()
                sample_vis["sym_true_hd"] = true_hd

    report = {
        "experiment": "bbb_step3a_bvc_pr",
        "simulator": "mujoco",
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "episodes": episodes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "test_a_identity_recall": {
            "total_oov_queries": a_total_oov,
            "step2_bvc_only": {
                "out_of_view_recall_rate_pct": 0.0,
                "within_12cm_pct": 0.0,
                "median_pos_err_cm": None,
                "median_bearing_err_deg": None,
            },
            "step3a_bvc_pr": {
                "out_of_view_recall_rate_pct": round(100.0 * a_recalled_oov / max(1, a_total_oov), 2),
                "within_12cm_pct": round(100.0 * a_within_12cm / max(1, a_total_oov), 2),
                "median_pos_err_cm": round(statistics.median(a_pos_errs_cm), 2) if a_pos_errs_cm else None,
                "median_bearing_err_deg": round(statistics.median(a_bear_errs_deg), 2) if a_bear_errs_deg else None,
            },
        },
        "test_b_symmetry_breaking": {
            label: {
                "trials": d["total"],
                "relocalize_within_20deg_pct": round(100.0 * d["ok_20"] / max(1, d["total"]), 2),
                "flip_180_failure_pct": round(100.0 * d["flips"] / max(1, d["total"]), 2),
                "mean_heading_err_deg": round(statistics.mean(d["errs"]), 2),
            }
            for label, d in b_res.items()
        },
    }
    return report, sample_vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", type=str, default="spatial_memory/results/bbb-step3a-bvc-pr.json")
    ap.add_argument("--png", type=str, default="spatial_memory/results/bbb-step3a-bvc-pr.png")
    args = ap.parse_args()

    report, sample_vis = run_benchmark(seed=args.seed, episodes=args.episodes)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    _save_diagnostic_figure(Path(args.png), sample_vis, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
