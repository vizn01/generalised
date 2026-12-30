"""Step 4 Benchmark: Translational Velocity Gating + Mental Navigation ("Imagining the Future").

Tests Step 4 of Byrne, Becker & Burgess (2007) in real MuJoCo 360-degree stereo
RGB rooms (zero GT depth, zero GT boxes/positions!):

  - Robot maps a randomized room (grey walls + 4 objects) from `(0, 0)`.
  - Without moving, it imagines what its egocentric Parietal Window (`PW`) will
    see at 4 UNVISITED future poses `(dx, dy, target_hd)` 30-40 cm away!
  - Compares:
      * `step3b_rotate_only`: Step 3b (can rotate HD in place, no translation gate).
      * `step4_mental_navigation`: Step 4 (TranslationalVelocityGate + HD + RSC).
  - Also tests imagined path safety (`path_clear`) on 120 candidate moves
    (60 clear open-space steps vs. 60 steps that would hit a wall).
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
    IMG_H,
    IMG_W,
    _gt_allo_boundary_map_and_rays,
    _ray_error_cm,
    _score_binary_map,
    _set_head_direction,
)
from spatial_memory.experiments.bbb_step3a_bvc_pr import (
    OBJECT_NAMES,
    _build_multi_object_arena_xml,
    _sample_test_a_arena,
    _stereo_rgb_to_walls_and_objects,
)
from spatial_memory.bbb_ego_allo import BBBEgoAlloStep4, PolarGridSpec, wrap_pi


def _point_to_walls_min_dist(px: float, py: float, walls: list[dict]) -> float:
    """Exact 2D distance from point (px, py) to nearest oriented wall OBB."""
    min_d = 1e9
    for w in walls:
        cx, cy = w["center"]
        lx, ly = w["size_xy"]
        yaw = w["yaw_rad"]
        c, s = math.cos(-yaw), math.sin(-yaw)
        rx = (px - cx) * c - (py - cy) * s
        ry = (px - cx) * s + (py - cy) * c
        d = math.hypot(max(abs(rx) - lx, 0.0), max(abs(ry) - ly, 0.0))
        if d < min_d:
            min_d = d
    return min_d


def _gt_path_is_clear(dx: float, dy: float, walls: list[dict], clearance_m: float = 0.14) -> bool:
    n = max(6, int(math.ceil(math.hypot(dx, dy) / 0.03)) + 1)
    for k in range(1, n + 1):
        t = k / float(n)
        if _point_to_walls_min_dist(t * dx, t * dy, walls) < clearance_m:
            return False
    return True


def _transform_walls_to_ego_pose(
    walls: list[dict], dx_w: float, dy_w: float, hd_rad: float
) -> list[dict]:
    """Express world walls in the egocentric frame of future pose (dx_w, dy_w, hd_rad)."""
    c, s = math.cos(hd_rad), math.sin(hd_rad)
    out = []
    for w in walls:
        rx = w["center"][0] - dx_w
        ry = w["center"][1] - dy_w
        er = rx * c - ry * s
        ef = rx * s + ry * c
        out.append({"center": (er, ef), "size_xy": w["size_xy"], "yaw_rad": w["yaw_rad"] + hd_rad})
    return out


def _save_diagnostic_figure(out_png: Path, sample_vis: dict, report: dict) -> None:
    spec: PolarGridSpec = sample_vis["spec"]
    theta_edges = np.linspace(-math.pi, math.pi, spec.n_ang + 1)
    r_edges = np.linspace(spec.r_min_m - 0.025, spec.r_max_m + 0.025, spec.n_r + 1)
    obj_colors = {"box": "#ef4444", "cylinder": "#3b82f6", "sphere": "#eab308", "capsule": "#22c55e"}

    fig = plt.figure(figsize=(15.5, 9.0), dpi=140)
    dx, dy, qhd = sample_vis["dx"], sample_vis["dy"], sample_vis["hd"]
    pose_str = f"dx={dx*100:+.0f}cm, dy={dy*100:+.0f}cm, HD={math.degrees(qhd):+.0f}°"

    # Row 1: GT Future View vs Step 3b (Rotate Only) vs Step 4 (Mental Navigation)
    for col_idx, (map_key, obj_key, title, cmap) in enumerate([
        ("gt_ego_occ", "gt_ego_objs", f"TRUE Future View at Unvisited Pose\n({pose_str})", "Greens"),
        ("s3b_pw_walls", "s3b_objs", "Step 3b: Rotate-Only Baseline\n(Stuck at (0,0) — Wrong Distances!)", "Oranges"),
        ("s4_pw_walls", "s4_objs", "Step 4: Imagined Future PW\n(Translational Gating + HD + RSC)", "plasma"),
    ], start=1):
        ax = fig.add_subplot(2, 3, col_idx, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.pcolormesh(theta_edges, r_edges, sample_vis[map_key], cmap=cmap, vmin=0.0, vmax=1.0, shading="auto", alpha=0.85)
        fov_r = np.linspace(0.15, 1.35, 10)
        ax.plot(np.full_like(fov_r, math.radians(-28)), fov_r, color="gray", linestyle="--", linewidth=1.1)
        ax.plot(np.full_like(fov_r, math.radians(+28)), fov_r, color="gray", linestyle="--", linewidth=1.1)
        for name in OBJECT_NAMES:
            gr, gb = sample_vis["gt_ego_objs"][name]
            ax.scatter([gb], [gr], s=105, facecolors="none", edgecolors=obj_colors[name], linewidths=2.0)
            if obj_key != "gt_ego_objs":
                est = sample_vis[obj_key].get(name)
                if est is not None:
                    ax.scatter([est[1]], [est[0]], s=65, color=obj_colors[name], marker="*")
        ax.set_title(title, fontsize=10, pad=12)
        ax.set_yticks([0.4, 0.8, 1.2])

    # Row 2 Col 1: Future Wall F1 & FOV Visibility Accuracy
    s3 = report["test_a_future_view"]["step3b_rotate_only"]
    s4 = report["test_a_future_view"]["step4_mental_navigation"]

    ax4 = fig.add_subplot(2, 3, 4)
    metrics = ["Future Wall\nMap F1", "Future Obj\nFOV Acc", "Obj Within\n15 cm"]
    v3 = [s3["future_wall_f1_pct"], s3["future_obj_fov_acc_pct"], s3["future_obj_within_15cm_pct"]]
    v4 = [s4["future_wall_f1_pct"], s4["future_obj_fov_acc_pct"], s4["future_obj_within_15cm_pct"]]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax4.bar(x - w / 2, v3, w, color="#f59e0b", label="Step 3b (Rotate Only)")
    b2 = ax4.bar(x + w / 2, v4, w, color="#10b981", label="Step 4 (Mental Nav)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics, fontsize=9)
    ax4.set_ylim(0, 114)
    ax4.set_ylabel("Accuracy / F1 (% — higher)")
    ax4.set_title("Test A: Future Viewpoint Prediction\n(80 Unvisited Poses, 30-40 cm Away)", fontsize=10)
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8, loc="upper left")

    # Row 2 Col 2: Future Distance Errors (cm — lower is better!)
    ax5 = fig.add_subplot(2, 3, 5)
    e_metrics = ["Future Wall\nRay Err (cm)", "Future Obj\nPos Err (cm)", "Future Obj\nBear Err (°)"]
    e3 = [s3["future_wall_ray_err_cm"], s3["future_obj_pos_err_cm"], s3["future_obj_bearing_err_deg"]]
    e4 = [s4["future_wall_ray_err_cm"], s4["future_obj_pos_err_cm"], s4["future_obj_bearing_err_deg"]]
    x2 = np.arange(len(e_metrics))
    b3 = ax5.bar(x2 - w / 2, e3, w, color="#ef4444", label="Step 3b (Rotate Only)")
    b4 = ax5.bar(x2 + w / 2, e4, w, color="#10b981", label="Step 4 (Mental Nav)")
    for b in list(b3) + list(b4):
        h = b.get_height()
        ax5.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax5.set_xticks(x2)
    ax5.set_xticklabels(e_metrics, fontsize=9)
    ax5.set_ylim(0, max(e3) * 1.25)
    ax5.set_ylabel("Median Error (cm or deg — lower)")
    ax5.set_title("Metric Error at Unvisited Future Poses", fontsize=10)
    ax5.grid(axis="y", alpha=0.3)
    ax5.legend(fontsize=8, loc="upper right")

    # Row 2 Col 3: Test B Imagined Path Safety Summary
    tb = report["test_b_path_safety"]
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    txt = (
        f"Step 4 Mental Navigation Summary\n"
        f"-----------------------------------------\n"
        f"Unvisited Future Poses:   {report['test_a_future_view']['total_future_poses']}\n"
        f"Rollout Latency (CPU):    {report['avg_imagination_ms']:.2f} ms / pose\n\n"
        f"Wall Ray Error:   {s3['future_wall_ray_err_cm']:.1f} cm -> {s4['future_wall_ray_err_cm']:.1f} cm\n"
        f"Obj Pos Error:    {s3['future_obj_pos_err_cm']:.1f} cm -> {s4['future_obj_pos_err_cm']:.1f} cm\n"
        f"Obj Bearing Err:  {s3['future_obj_bearing_err_deg']:.1f}°  -> {s4['future_obj_bearing_err_deg']:.1f}°\n"
        f"FOV Visibility:   {s3['future_obj_fov_acc_pct']:.1f}% -> {s4['future_obj_fov_acc_pct']:.1f}%\n\n"
        f"Test B: Imagined Path Safety ({tb['total_moves']} moves)\n"
        f"  Overall Safety Acc:     {tb['overall_accuracy_pct']:.1f}%\n"
        f"  Wall Collision Catch:   {tb['collision_recall_pct']:.1f}%\n"
        f"  Clear Path Precision:   {tb['clear_path_precision_pct']:.1f}%\n"
    )
    ax6.text(0.04, 0.5, txt, fontsize=9.8, family="monospace", va="center",
             bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    fig.suptitle(
        "Byrne, Becker & Burgess (2007) Step 4: Translational Velocity Gating + Mental Navigation ('Imagining the Future')",
        fontsize=12.5,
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

    acc = {
        k: {"wall_f1": [], "wall_ray_cm": [], "obj_pos_cm": [], "obj_bear_deg": [], "obj_ok15": 0, "obj_tot": 0, "fov_ok": 0, "fov_tot": 0}
        for k in ("step3b_rotate_only", "step4_mental_navigation")
    }
    safety_tp = safety_tn = safety_fp = safety_fn = 0  # positive = collision (blocked)
    imag_times_ms: list[float] = []
    sample_vis: dict = {"spec": spec}
    total_future_poses = 0

    for ep in range(episodes):
        walls, objs = _sample_test_a_arena(rng)
        model = mujoco.MjModel.from_xml_string(_build_multi_object_arena_xml(walls, objs))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

        sys4 = BBBEgoAlloStep4(spec=spec, object_names=OBJECT_NAMES, n_hd=72, use_visual_anchor=True, use_pr_for_hd_anchor=True)
        sys4.reset_working_memory(0.0)

        for idx, hd in enumerate(scan_headings):
            _set_head_direction(model, data, hd)
            renderer.update_scene(data, camera="left_cam"); l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam"); r_rgb = renderer.render().copy()
            w_pts, o_pts = _stereo_rgb_to_walls_and_objects(l_rgb, r_rgb)
            omega = 0.0 if idx == 0 else math.radians(30.0)
            sys4.observe_with_objects(w_pts, o_pts, omega_rad_s=omega, dt_s=1.0, update_map=True)
        renderer.close()

        # --- Test A: 4 Unvisited Future Poses (30-40 cm away in safe open space) ---
        future_poses = []
        for _ in range(40):
            if len(future_poses) >= 4:
                break
            ang = rng.uniform(-math.pi, math.pi)
            dist = rng.uniform(0.30, 0.40)
            dx, dy = dist * math.sin(ang), dist * math.cos(ang)
            # Ensure future pose is in real open space (not inside a wall or object)
            if _gt_path_is_clear(dx, dy, walls, clearance_m=0.22) and all(
                math.hypot(dx - o["pos"][0], dy - o["pos"][1]) >= 0.22 for o in objs
            ):
                future_poses.append((dx, dy, rng.uniform(-math.pi, math.pi)))

        for p_idx, (dx, dy, q_hd) in enumerate(future_poses):
            total_future_poses += 1
            q_walls = _transform_walls_to_ego_pose(walls, dx, dy, q_hd)
            gt_ego_occ, gt_ego_rays, gt_ego_free = _gt_allo_boundary_map_and_rays(q_walls, spec)

            # Exact GT object egocentric polar positions & FOV visibility at future pose
            c, s = math.cos(q_hd), math.sin(q_hd)
            gt_ego_objs: dict[str, tuple[float, float]] = {}
            gt_in_fov: dict[str, bool] = {}
            for o in objs:
                rx, ry = o["pos"][0] - dx, o["pos"][1] - dy
                er, ef = rx * c - ry * s, rx * s + ry * c
                gt_r, gt_b = math.hypot(er, ef), math.atan2(er, ef)
                gt_ego_objs[o["name"]] = (gt_r, gt_b)
                gt_in_fov[o["name"]] = (abs(gt_b) <= spec.half_fov_rad) and (gt_r <= spec.r_max_m)

            # Run BOTH Step 3b (rotate-only) and Step 4 (translational velocity gating)
            res_3b = sys4.imagine_future_pose(dx, dy, target_hd_rad=q_hd, use_translation_gate=False)
            t_i0 = time.perf_counter()
            res_4 = sys4.imagine_future_pose(dx, dy, target_hd_rad=q_hd, use_translation_gate=True)
            imag_times_ms.append((time.perf_counter() - t_i0) * 1000.0)

            for key, res in (("step3b_rotate_only", res_3b), ("step4_mental_navigation", res_4)):
                pw_w = res["pw_walls"]
                sc = _score_binary_map((pw_w >= 0.42).astype(np.float32), gt_ego_occ, gt_ego_free)
                acc[key]["wall_f1"].append(sc["f1"])
                r_err = _ray_error_cm(res["wall_rays_m"], gt_ego_rays)
                if r_err is not None:
                    acc[key]["wall_ray_cm"].append(r_err)

                for name in OBJECT_NAMES:
                    gt_r, gt_b = gt_ego_objs[name]
                    if gt_r > spec.r_max_m - 0.05 or gt_r < spec.r_min_m + 0.03:
                        continue
                    pred_info = res["object_predictions"][name]
                    acc[key]["fov_tot"] += 1
                    if bool(pred_info["in_fov"]) == bool(gt_in_fov[name]):
                        acc[key]["fov_ok"] += 1
                    est = pred_info["ego_polar"]
                    acc[key]["obj_tot"] += 1
                    if est is not None:
                        er_g, ef_g = gt_r * math.sin(gt_b), gt_r * math.cos(gt_b)
                        er_e, ef_e = est[0] * math.sin(est[1]), est[0] * math.cos(est[1])
                        p_cm = math.hypot(er_e - er_g, ef_e - ef_g) * 100.0
                        b_deg = math.degrees(abs(wrap_pi(est[1] - gt_b)))
                        acc[key]["obj_pos_cm"].append(p_cm)
                        acc[key]["obj_bear_deg"].append(b_deg)
                        if p_cm <= 15.0:
                            acc[key]["obj_ok15"] += 1

            if ep == 0 and p_idx == 0:
                sample_vis.update({
                    "dx": dx, "dy": dy, "hd": q_hd,
                    "gt_ego_occ": gt_ego_occ,
                    "gt_ego_objs": gt_ego_objs,
                    "s3b_pw_walls": res_3b["pw_walls"].copy(),
                    "s3b_objs": {n: res_3b["object_predictions"][n]["ego_polar"] for n in OBJECT_NAMES},
                    "s4_pw_walls": res_4["pw_walls"].copy(),
                    "s4_objs": {n: res_4["object_predictions"][n]["ego_polar"] for n in OBJECT_NAMES},
                })

        # --- Test B: Imagined Path Safety (3 clear moves + 3 wall-colliding moves per room) ---
        clear_moves = [(dx, dy) for (dx, dy, _) in future_poses[:3]]
        blocked_moves = []
        for w in walls[:3]:
            # Step straight toward each wall center (guaranteed collision!)
            wx, wy = w["center"]
            blocked_moves.append((wx, wy))
        for dx, dy in clear_moves + blocked_moves:
            gt_clear = _gt_path_is_clear(dx, dy, walls, clearance_m=0.14)
            pred_clear = sys4.imagine_future_pose(dx, dy, target_hd_rad=0.0, use_translation_gate=True)["path_clear"]
            gt_blocked = not gt_clear
            pred_blocked = not pred_clear
            if gt_blocked and pred_blocked:
                safety_tp += 1
            elif (not gt_blocked) and (not pred_blocked):
                safety_tn += 1
            elif (not gt_blocked) and pred_blocked:
                safety_fp += 1
            else:
                safety_fn += 1

    tot_moves = safety_tp + safety_tn + safety_fp + safety_fn
    report = {
        "experiment": "bbb_step4_mental_navigation",
        "simulator": "mujoco",
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "episodes": episodes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "avg_imagination_ms": round(statistics.mean(imag_times_ms), 2),
        "test_a_future_view": {
            "total_future_poses": total_future_poses,
            **{
                key: {
                    "future_wall_f1_pct": round(100.0 * statistics.mean(d["wall_f1"]), 2),
                    "future_wall_ray_err_cm": round(statistics.median(d["wall_ray_cm"]), 2),
                    "future_obj_pos_err_cm": round(statistics.median(d["obj_pos_cm"]), 2),
                    "future_obj_bearing_err_deg": round(statistics.median(d["obj_bear_deg"]), 2),
                    "future_obj_within_15cm_pct": round(100.0 * d["obj_ok15"] / max(1, d["obj_tot"]), 2),
                    "future_obj_fov_acc_pct": round(100.0 * d["fov_ok"] / max(1, d["fov_tot"]), 2),
                }
                for key, d in acc.items()
            },
        },
        "test_b_path_safety": {
            "total_moves": tot_moves,
            "overall_accuracy_pct": round(100.0 * (safety_tp + safety_tn) / max(1, tot_moves), 2),
            "collision_recall_pct": round(100.0 * safety_tp / max(1, safety_tp + safety_fn), 2),
            "clear_path_precision_pct": round(100.0 * safety_tn / max(1, safety_tn + safety_fn), 2),
        },
    }
    return report, sample_vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", type=str, default="spatial_memory/results/bbb-step4-mental-navigation.json")
    ap.add_argument("--png", type=str, default="spatial_memory/results/bbb-step4-mental-navigation.png")
    args = ap.parse_args()

    report, sample_vis = run_benchmark(seed=args.seed, episodes=args.episodes)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    _save_diagnostic_figure(Path(args.png), sample_vis, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
