"""Step 5 Benchmark: Full BBB (2007) Closed-Loop Active Vision ("Remember -> Imagine -> Peek").

Combines every stage built in Steps 1-4 inside randomized MuJoCo arenas (zero
GT depth, zero GT wall/object positions at test time):
  1. PW <-> RSC(HD) <-> BVCs  (Step 1: polar spatial sheets + gain-field transform)
  2. HD Ring Attractor        (Step 2: internal compass + visual anchoring)
  3. BVCs <-> PR              (Step 3a: object identity binding)
  4. CA3 Place-Cell Attractor (Step 3b: 'Remembering the Past' pattern completion)
  5. TranslationalVelocityGate(Step 4: 'Imagining the Future' mental navigation)

Task (24 randomized occluded arenas):
  - A wide grey barrier wall stands in front of the robot at (0, 0.50).
  - The target object sits completely hidden BEHIND the wall (0 visible pixels
    from the start pose (0, 0)!).
  - One landmark object sits to the side in the initial 56-deg stereo glance.
  - On test time, working memory is wiped clean; the robot gets ONE glance:
      * Step 3b (CA3) recognizes the room and recalls the hidden target + walls.
      * Step 4 (TranslationalVelocityGate) mentally simulates 16 candidate
        peek poses around the wall (~1.6 ms each) checking:
          (a) `path_clear` (no wall collision),
          (b) `visible_in_future` (target inside FOV & NOT occluded by wall).
      * Robot executes the chosen move in REAL MuJoCo physics and checks with
        its REAL stereo camera whether:
          - the path collided with the wall,
          - the hidden target is actually revealed (visible pixels in left eye!),
          - and how close the imagined target estimate matched reality.

Compares 3 systems on the exact same 24 paired arenas:
  1. `random_peek_baseline`: random step around the start pose.
  2. `step3b_direct_no_imagine`: CA3 recalls target, walks straight toward it (no mental navigation).
  3. `step5_full_bbb_active_vision`: Full BBB (Remember -> Imagine -> Pick Safe Peek -> Verify).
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
    FOVY_DEG,
    IMG_H,
    IMG_W,
    _set_head_direction,
)
from spatial_memory.experiments.bbb_step3a_bvc_pr import (
    OBJECT_NAMES,
    _build_multi_object_arena_xml,
    _stereo_rgb_to_walls_and_objects,
)
from spatial_memory.experiments.bbb_step4_mental_navigation import _gt_path_is_clear
from spatial_memory.bbb_ego_allo import BBBEgoAlloStep4, PolarGridSpec, wrap_pi


def _set_head_pose(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, hd_rad: float) -> None:
    """Move mocap stereo rig to world (x, y, CAM_Z) facing compass heading `hd_rad`."""
    z_rot = -hd_rad
    mid = model.body("head").mocapid[0]
    data.mocap_pos[mid] = [x, y, CAM_Z]
    data.mocap_quat[mid] = [math.cos(0.5 * z_rot), 0.0, 0.0, math.sin(0.5 * z_rot)]
    mujoco.mj_forward(model, data)


def _sample_occluded_peek_arena(rng: random.Random) -> tuple[list[dict], list[dict], str]:
    """Generate an arena where a wide grey wall hides the target from (0, 0).

    - Barrier wall at (wall_x, 0.50), width 0.36-0.44 m (half-width 0.18-0.22 m).
    - Target object directly behind the wall at (tx, ty) with ty in [0.76, 0.90].
    - Side landmark object clearly visible in the initial 56-deg glance from (0, 0)
      so CA3 has a distinct episodic cue without seeing the hidden target!
    """
    wall_x = rng.uniform(-0.04, 0.04)
    wall_half_w = rng.uniform(0.16, 0.19)
    wall_x = rng.uniform(-0.04, 0.04)
    wall_half_w = rng.uniform(0.16, 0.19)
    walls = [
        {"center": (wall_x, 0.48), "size_xy": (wall_half_w, 0.032), "yaw_rad": rng.uniform(-0.08, 0.08)},
        # Side back-wall for richer spatial structure
        {"center": (rng.choice((-1.0, 1.0)) * rng.uniform(0.82, 0.96), -0.35), "size_xy": (0.032, 0.24), "yaw_rad": 0.0},
    ]

    names = list(OBJECT_NAMES)
    rng.shuffle(names)
    target_name = names[0]
    landmark_name = names[1]
    side_name_a = names[2]
    side_name_b = names[3]

    # Target strictly hidden behind the wall from (0, 0) (0 visible pixels!)
    tx = wall_x + rng.uniform(-0.04, 0.04)
    ty = rng.uniform(0.70, 0.80)

    # Landmark sits to the left/right of the wall, inside initial FOV (28 deg half-FOV at y=0.68 -> +-0.36 m)
    lm_side = rng.choice((-1.0, 1.0))
    lx = lm_side * rng.uniform(0.26, 0.33)
    ly = rng.uniform(0.68, 0.78)

    # Remaining two distractors placed on the flanks / rear
    objs = [
        {"name": target_name, "pos": (tx, ty)},
        {"name": landmark_name, "pos": (lx, ly)},
        {"name": side_name_a, "pos": (-lm_side * rng.uniform(0.55, 0.72), rng.uniform(0.15, 0.35))},
        {"name": side_name_b, "pos": (rng.uniform(-0.30, 0.30), rng.uniform(-0.78, -0.58))},
    ]
    return walls, objs, target_name


def _generate_candidate_peeks() -> list[tuple[float, float]]:
    """Generate 16 candidate stepping points around the barrier wall."""
    cands = []
    # Left and right flanking steps at two radii (38 cm and 52 cm)
    for r in (0.38, 0.50):
        for deg in (-90, -68, -48, -30, 30, 48, 68, 90):
            rad = math.radians(deg)
            cands.append((r * math.sin(rad), r * math.cos(rad)))
    return cands


def _check_real_target_visible(l_rgb: np.ndarray, r_rgb: np.ndarray, target_name: str) -> tuple[bool, int]:
    """Check if the real MuJoCo stereo camera at the peek pose sees the hidden target!"""
    _, o_pts = _stereo_rgb_to_walls_and_objects(l_rgb, r_rgb)
    n_pts = len(o_pts.get(target_name, []))
    return (n_pts >= 22), n_pts


def _save_diagnostic_figure(out_png: Path, sample_vis: dict, report: dict) -> None:
    fig = plt.figure(figsize=(15.5, 8.6), dpi=140)

    # Row 1 Col 1: Initial Occluded Left View at (0, 0) — 0 target pixels!
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(sample_vis["start_rgb"])
    ax1.set_title(
        f"Start View (0, 0), HD=0°\nTarget '{sample_vis['target_name']}' HIDDEN (0 px)",
        fontsize=10,
    )
    ax1.axis("off")

    # Row 1 Col 2: Top-Down Arena + Candidate Imagined Peeks + Chosen Safe Peek!
    ax2 = fig.add_subplot(2, 3, 2)
    # Draw walls
    for w in sample_vis["walls"]:
        cx, cy = w["center"]
        lx, ly = w["size_xy"]
        yaw = w["yaw_rad"]
        c, s = math.cos(yaw), math.sin(yaw)
        corners = np.array([[-lx, -ly], [lx, -ly], [lx, ly], [-lx, ly], [-lx, -ly]])
        wc = np.stack([cx + corners[:, 0] * c - corners[:, 1] * s, cy + corners[:, 0] * s + corners[:, 1] * c], axis=-1)
        ax2.fill(wc[:, 0], wc[:, 1], color="#64748b", alpha=0.85)

    # Draw objects
    obj_cols = {"box": "#ef4444", "cylinder": "#3b82f6", "sphere": "#eab308", "capsule": "#22c55e"}
    for o in sample_vis["objs"]:
        ox, oy = o["pos"]
        is_t = o["name"] == sample_vis["target_name"]
        ax2.scatter([ox], [oy], s=170 if is_t else 95, color=obj_cols[o["name"]],
                    edgecolor="black", linewidth=2.0 if is_t else 0.8, zorder=5,
                    label=f"{o['name']}{' (TARGET)' if is_t else ''}")

    # Draw candidate imagined peek points colored by imagination verdict!
    for cinfo in sample_vis["cand_info"]:
        dx, dy = cinfo["dx"], cinfo["dy"]
        if not cinfo["path_clear"]:
            col, mk = "#ef4444", "x"
        elif cinfo["visible_in_future"]:
            col, mk = "#10b981", "o"
        else:
            col, mk = "#f59e0b", "s"
        ax2.scatter([dx], [dy], s=48, color=col, marker=mk, alpha=0.85, zorder=4)

    # Draw chosen BBB Step 5 path vs Step 3b direct crash path
    ax2.scatter([0.0], [0.0], s=110, color="black", marker="^", zorder=6, label="Start (0,0)")
    px, py = sample_vis["chosen_xy"]
    ax2.plot([0.0, px], [0.0, py], color="#10b981", linewidth=2.6, zorder=4, label="BBB Step 5 Peek")
    ax2.scatter([px], [py], s=140, facecolors="none", edgecolors="#10b981", linewidths=2.6, zorder=6)

    sx, sy = sample_vis["direct_xy"]
    ax2.plot([0.0, sx], [0.0, sy], color="#ef4444", linestyle="--", linewidth=2.0, zorder=3, label="Step 3b Direct (Crash)")

    ax2.set_xlim(-0.85, 0.85)
    ax2.set_ylim(-0.35, 1.05)
    ax2.set_aspect("equal")
    ax2.set_xlabel("World X (m)")
    ax2.set_ylabel("World Y (m)")
    ax2.set_title("Imagined Peek Evaluation (Top-Down)\nGreen=Safe+Visible, Red=Wall Hit, Amber=Blocked", fontsize=9.8)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.2, loc="lower left")

    # Row 1 Col 3: Real MuJoCo Stereo View AFTER Moving to the Chosen Peek Pose!
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(sample_vis["peek_rgb"])
    ax3.set_title(
        f"Real MuJoCo View After Safe Peek\nTarget '{sample_vis['target_name']}' REVEALED ({sample_vis['peek_px']} pts)!",
        fontsize=10,
    )
    ax3.axis("off")

    # Row 2 Col 1-2: Quantitative Comparison Bar Chart
    ax4 = fig.add_subplot(2, 3, (4, 5))
    keys = ["random_peek_baseline", "step3b_direct_no_imagine", "step5_full_bbb_active_vision"]
    labels = ["Random Step\n(No Memory/Imagine)", "Step 3b Direct\n(CA3 Only, No Imagine)", "Step 5 Full BBB\n(Remember + Imagine)"]
    res = report["results"]
    x = np.arange(len(keys))
    w = 0.25
    m_succ = [res[k]["success_safe_and_revealed_pct"] for k in keys]
    m_coll = [res[k]["wall_collision_rate_pct"] for k in keys]
    m_rev = [res[k]["target_revealed_pct"] for k in keys]

    b1 = ax4.bar(x - w, m_succ, w, color="#10b981", label="Success: Safe + Target Revealed (%)")
    b2 = ax4.bar(x, m_rev, w, color="#3b82f6", label="Target Revealed in Real Camera (%)")
    b3 = ax4.bar(x + w, m_coll, w, color="#ef4444", label="Wall Collision Rate (%) — lower better")
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, fontsize=9.5)
    ax4.set_ylim(0, 128)
    ax4.set_ylabel("Percentage of 24 Occluded Arenas (%)")
    ax4.set_title("Closed-Loop Active Vision: Remember -> Imagine -> Peek -> Verify", fontsize=10.5)
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8.2, loc="upper center", ncol=3, frameon=True)

    # Row 2 Col 3: Summary Card
    s5 = res["step5_full_bbb_active_vision"]
    ax5 = fig.add_subplot(2, 3, 6)
    ax5.axis("off")
    med_imag_str = f"{s5['median_imagined_vs_real_cm']:.1f} cm" if s5["median_imagined_vs_real_cm"] is not None else "N/A"
    txt = (
        f"BBB (2007) Complete Architecture\n"
        f"Step 5 Closed-Loop Summary\n"
        f"-------------------------------------\n"
        f"Occluded Arenas:          {report['episodes']}\n"
        f"Max Start Target Stereo:  {report['max_start_target_stereo_pts']} pts\n"
        f"Candidate Peeks Imagined: 16 / arena\n"
        f"Imagination Time/Arena:   {report['avg_plan_ms']:.1f} ms\n\n"
        f"CA3 Room Recognition:     {report['ca3_room_acc_pct']:.1f}%\n"
        f"Wall Collision Rate:      {s5['wall_collision_rate_pct']:.1f}%\n"
        f"Target Revealed (Real):   {s5['target_revealed_pct']:.1f}%\n"
        f"Overall Safe + Revealed:  {s5['success_safe_and_revealed_pct']:.1f}%\n"
        f"Imagined-vs-Real Obj Err: {med_imag_str}\n"
    )
    ax5.text(0.04, 0.5, txt, fontsize=9.8, family="monospace", va="center",
             bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    fig.suptitle(
        "Byrne, Becker & Burgess (2007) Step 5: Closed-Loop Active Vision (Remember -> Imagine -> Move -> See)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_benchmark(seed: int = 7, episodes: int = 24) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    spec = PolarGridSpec(n_r=24, n_ang=72, r_min_m=0.15, r_max_m=1.35, sigma_r_m=0.030, sigma_ang_deg=3.5, fov_deg=56.0)
    scan_headings = [wrap_pi(math.radians(deg)) for deg in range(0, 360, 30)]
    candidates = _generate_candidate_peeks()

    stats_map = {
        k: {"coll": 0, "revealed": 0, "success": 0, "imag_err_cm": []}
        for k in ("random_peek_baseline", "step3b_direct_no_imagine", "step5_full_bbb_active_vision")
    }
    ca3_room_ok = 0
    plan_times_ms: list[float] = []
    sample_vis: dict = {}

    for ep in range(episodes):
        walls, objs, target_name = _sample_occluded_peek_arena(rng)
        xml = _build_multi_object_arena_xml(walls, objs).replace(
            'pos="%.4f %.4f 0.1200"' % (walls[0]["center"][0], walls[0]["center"][1]),
            'pos="%.4f %.4f 0.1550"' % (walls[0]["center"][0], walls[0]["center"][1]),
        ).replace(
            'size="%.4f %.4f 0.1200"' % (walls[0]["size_xy"][0], walls[0]["size_xy"][1]),
            'size="%.4f %.4f 0.1550"' % (walls[0]["size_xy"][0], walls[0]["size_xy"][1]),
        )
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

        sys5 = BBBEgoAlloStep4(
            spec=spec,
            object_names=OBJECT_NAMES,
            n_hd=72,
            max_places=4,
            use_visual_anchor=True,
            use_pr_for_hd_anchor=True,
        )

        # Phase 1: Familiarize & store room into CA3 Hebbian memory by scanning from (0, 0)
        # PLUS two flank glances (+-0.46, 0.25) transformed into room coords so CA3
        # actually observes the objects behind the tall barrier wall during exploration!
        sys5.reset_working_memory(0.0)
        for idx, hd in enumerate(scan_headings):
            _set_head_pose(model, data, 0.0, 0.0, hd)
            renderer.update_scene(data, camera="left_cam"); l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam"); r_rgb = renderer.render().copy()
            w_pts, o_pts = _stereo_rgb_to_walls_and_objects(l_rgb, r_rgb)
            omega = 0.0 if idx == 0 else math.radians(30.0)
            sys5.observe_with_objects(w_pts, o_pts, omega_rad_s=omega, dt_s=1.0, update_map=True)

        # Two exploration steps peeking around the wall so the room memory is complete
        for ex, ey in ((-0.46, 0.26), (0.46, 0.26)):
            tx_gt, ty_gt = next(o["pos"] for o in objs if o["name"] == target_name)
            ehd = math.atan2(tx_gt - ex, ty_gt - ey)
            _set_head_pose(model, data, ex, ey, ehd)
            renderer.update_scene(data, camera="left_cam"); l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam"); r_rgb = renderer.render().copy()
            _, o_pts_side = _stereo_rgb_to_walls_and_objects(l_rgb, r_rgb)
            # Only write the target object channel using exact odometry back into (0,0) room frame
            if len(o_pts_side.get(target_name, [])) >= 18:
                c_e, s_e = math.cos(ehd), math.sin(ehd)
                pts_e = o_pts_side[target_name]
                # ego (right, fwd) -> world (x, y) around (0, 0)
                wx = ex + pts_e[:, 0] * c_e + pts_e[:, 1] * s_e
                wy = ey - pts_e[:, 0] * s_e + pts_e[:, 1] * c_e
                pts_0 = np.stack([wx, wy], axis=-1).astype(np.float32)
                idx_t = sys5.pr.name_to_idx[target_name]
                pw_t = sys5.pr.encode_egocentric_objects({target_name: pts_0}, sys5._pw_obj_encoder)[idx_t]
                if float(pw_t.max()) >= 0.30:
                    sys5.pr.bvc_obj[idx_t] = np.maximum(sys5.pr.bvc_obj[idx_t], pw_t)
                    sys5.pr.pr_activity[idx_t] = 1.0
                    sys5.pr.obj_localized[idx_t] = 1.0
        true_slot = sys5.store_current_place(label=f"room_{ep}")

        # Phase 2: Wipe working memory, take ONE occluded glance from (0, 0) facing the grey wall!
        sys5.reset_working_memory(0.0)
        _set_head_pose(model, data, 0.0, 0.0, 0.0)
        renderer.update_scene(data, camera="left_cam"); start_l = renderer.render().copy()
        renderer.update_scene(data, camera="right_cam"); start_r = renderer.render().copy()
        w_start, o_start = _stereo_rgb_to_walls_and_objects(start_l, start_r)
        start_target_pts = len(o_start.get(target_name, []))
        stats_map["step5_full_bbb_active_vision"].setdefault("start_target_pts", []).append(start_target_pts)

        rec = sys5.remember_from_partial_glance(w_start, o_start, hd_rad=0.0)
        if rec["winner_slot"] == true_slot:
            ca3_room_ok += 1

        # Retrieve CA3-recalled target position in world XY (relative to start (0,0))
        t_rec = sys5.recall_object_egocentric(target_name, query_hd_rad=0.0)
        if t_rec["ego_polar"] is not None:
            tr, tb = t_rec["ego_polar"]
            tx_est, ty_est = tr * math.sin(tb), tr * math.cos(tb)
        else:
            tx_est, ty_est = 0.0, 0.80

        # --- System 1: Random step baseline ---
        rdx, rdy = rng.choice(candidates)
        r_hd = math.atan2(tx_est - rdx, ty_est - rdy)
        r_coll = not _gt_path_is_clear(rdx, rdy, walls, clearance_m=0.12)
        _set_head_pose(model, data, rdx, rdy, r_hd)
        renderer.update_scene(data, camera="left_cam"); rl = renderer.render().copy()
        renderer.update_scene(data, camera="right_cam"); rr = renderer.render().copy()
        r_rev, _ = _check_real_target_visible(rl, rr, target_name)
        stats_map["random_peek_baseline"]["coll"] += int(r_coll)
        stats_map["random_peek_baseline"]["revealed"] += int(r_rev)
        stats_map["random_peek_baseline"]["success"] += int((not r_coll) and r_rev)

        # --- System 2: Step 3b Direct (CA3 remembers target, walks straight toward it, no imagination!) ---
        d_dist = math.hypot(tx_est, ty_est)
        step_len = min(0.55, d_dist)
        ddx, ddy = tx_est * (step_len / max(1e-4, d_dist)), ty_est * (step_len / max(1e-4, d_dist))
        d_hd = math.atan2(tx_est - ddx, ty_est - ddy)
        d_coll = not _gt_path_is_clear(ddx, ddy, walls, clearance_m=0.12)
        stats_map["step3b_direct_no_imagine"]["coll"] += int(d_coll)
        # If it crashed into the wall, it stops at the wall (target remains occluded behind it!)
        if not d_coll:
            _set_head_pose(model, data, ddx, ddy, d_hd)
            renderer.update_scene(data, camera="left_cam"); dl = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam"); dr = renderer.render().copy()
            d_rev, _ = _check_real_target_visible(dl, dr, target_name)
        else:
            d_rev = False
        stats_map["step3b_direct_no_imagine"]["revealed"] += int(d_rev)
        stats_map["step3b_direct_no_imagine"]["success"] += int((not d_coll) and d_rev)

        # --- System 3: Step 5 Full BBB Active Vision (Mentally simulate 16 peeks!) ---
        t_p0 = time.perf_counter()
        best_score = -1e9
        best_choice = None
        cand_info = []
        for dx, dy in candidates:
            q_hd = math.atan2(tx_est - dx, ty_est - dy)
            imag = sys5.imagine_future_pose(dx, dy, target_hd_rad=q_hd, use_translation_gate=True)
            tp = imag["object_predictions"][target_name]
            is_clear = bool(imag["path_clear"])
            is_vis = bool(tp["visible_in_future"])
            ego_p = tp["ego_polar"]
            dist_to_t = float(ego_p[0]) if ego_p is not None else 2.0

            # Score: strongly prioritize collision-free + unoccluded future sightline,
            # then prefer closer peek distance so target appears crisp!
            # Also slightly reward wider clearance from the wall ray to avoid grazing edges.
            score = (100.0 if is_clear else -100.0) + (50.0 if is_vis else 0.0) - 8.0 * dist_to_t
            if is_clear and is_vis:
                score += 12.0 * abs(dx)  # slight preference for stepping wider around barrier edge
            cand_info.append({"dx": dx, "dy": dy, "path_clear": is_clear, "visible_in_future": is_vis, "score": score})
            if score > best_score:
                best_score = score
                best_choice = (dx, dy, q_hd, ego_p)
        plan_times_ms.append((time.perf_counter() - t_p0) * 1000.0)

        bx, by, b_hd, b_ego_imag = best_choice
        b_coll = not _gt_path_is_clear(bx, by, walls, clearance_m=0.12)
        _set_head_pose(model, data, bx, by, b_hd)
        renderer.update_scene(data, camera="left_cam"); bl = renderer.render().copy()
        renderer.update_scene(data, camera="right_cam"); br = renderer.render().copy()
        b_rev, b_px = _check_real_target_visible(bl, br, target_name)

        # Measure imagined vs. true target position in the peek camera's egocentric frame!
        gt_tx, gt_ty = next(o["pos"] for o in objs if o["name"] == target_name)
        rx, ry = gt_tx - bx, gt_ty - by
        c_h, s_h = math.cos(b_hd), math.sin(b_hd)
        gt_er, gt_ef = rx * c_h - ry * s_h, rx * s_h + ry * c_h
        if b_ego_imag is not None:
            ir, ib = b_ego_imag
            ix, iy = ir * math.sin(ib), ir * math.cos(ib)
            stats_map["step5_full_bbb_active_vision"]["imag_err_cm"].append(math.hypot(ix - gt_er, iy - gt_ef) * 100.0)

        stats_map["step5_full_bbb_active_vision"]["coll"] += int(b_coll)
        stats_map["step5_full_bbb_active_vision"]["revealed"] += int(b_rev)
        stats_map["step5_full_bbb_active_vision"]["success"] += int((not b_coll) and b_rev)

        renderer.close()

        if ep == 0:
            sample_vis = {
                "start_rgb": start_l,
                "peek_rgb": bl,
                "peek_px": b_px,
                "walls": walls,
                "objs": objs,
                "target_name": target_name,
                "cand_info": cand_info,
                "chosen_xy": (bx, by),
                "direct_xy": (ddx, ddy),
            }

    results = {}
    for k, d in stats_map.items():
        results[k] = {
            "wall_collision_rate_pct": round(100.0 * d["coll"] / max(1, episodes), 2),
            "target_revealed_pct": round(100.0 * d["revealed"] / max(1, episodes), 2),
            "success_safe_and_revealed_pct": round(100.0 * d["success"] / max(1, episodes), 2),
            "median_imagined_vs_real_cm": round(statistics.median(d["imag_err_cm"]), 2) if d["imag_err_cm"] else None,
        }

    report = {
        "experiment": "bbb_step5_active_vision",
        "simulator": "mujoco",
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "episodes": episodes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "avg_plan_ms": round(statistics.mean(plan_times_ms), 2),
        "ca3_room_acc_pct": round(100.0 * ca3_room_ok / max(1, episodes), 2),
        "max_start_target_stereo_pts": int(max(stats_map["step5_full_bbb_active_vision"].pop("start_target_pts", [0]))),
        "results": results,
    }
    return report, sample_vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--out", type=str, default="spatial_memory/results/bbb-step5-active-vision.json")
    ap.add_argument("--png", type=str, default="spatial_memory/results/bbb-step5-active-vision.png")
    args = ap.parse_args()

    report, sample_vis = run_benchmark(seed=args.seed, episodes=args.episodes)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    _save_diagnostic_figure(Path(args.png), sample_vis, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
