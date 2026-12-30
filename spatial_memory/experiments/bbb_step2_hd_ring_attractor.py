"""Step 2 Benchmark: Head Direction (HD) Ring Attractor + Visual Anchoring.

Tests Step 2 of the Byrne, Becker & Burgess (2007) Ego<->Allo neural circuit
in real 360-degree MuJoCo stereo RGB arenas under realistic noisy, biased
gyroscope head-rotation velocity (zero GT compass after t = 0!):

  omega_meas(t) = omega_true(t) + b_bias + N(0, sigma_omega^2)
    with b_bias ~ +-3.8 deg/step, sigma_omega = 3.5 deg/step over 3 full laps
    (1080 degrees = 36 steps).

Compares 4 systems on the exact same stereo observations & noisy gyro stream:
  1. `naive_gyro_integration`: raw dead-reckoning angle integration into RSC.
  2. `hd_ring_attractor_dark`: Step 2a neural HD Ring Attractor (visual anchor OFF).
  3. `hd_ring_attractor_anchored`: Step 2b Full HD Ring Attractor + BVC Visual Anchor.
  4. `oracle_hd_step1_ceiling`: Step 1 upper bound with noise-free oracle compass.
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
    _build_arena_xml,
    _gt_allo_boundary_map_and_rays,
    _ray_error_cm,
    _sample_scene_walls,
    _score_binary_map,
    _set_head_direction,
    _stereo_rgb_to_ego_boundary_points,
)
from spatial_memory.bbb_ego_allo import (
    BBBEgoAlloStep1,
    BBBEgoAlloStep2,
    PolarGridSpec,
    wrap_pi,
)


def _save_diagnostic_figure(
    out_png: Path,
    traces: dict[str, np.ndarray],
    sample_vis: dict,
    summary: dict,
) -> None:
    """Render a 2x3 scientific figure for Step 2 (HD Ring Attractor + Visual Anchor)."""
    spec: PolarGridSpec = sample_vis["spec"]
    theta_edges = np.linspace(-math.pi, math.pi, spec.n_ang + 1)
    r_edges = np.linspace(spec.r_min_m - 0.025, spec.r_max_m + 0.025, spec.n_r + 1)

    fig = plt.figure(figsize=(15.5, 9.2), dpi=140)

    # Row 1 Col 1-2: Heading Error over 3 Full Rotations (0 -> 1080 deg)
    ax1 = fig.add_subplot(2, 3, 1)
    steps_deg = np.arange(traces["naive_gyro_integration"].shape[1]) * 30.0
    for key, label, col, ls in (
        ("naive_gyro_integration", "Naive Gyro (Dead Reckoning)", "#ef4444", "--"),
        ("hd_ring_attractor_dark", "HD Ring Attractor (Dark)", "#f59e0b", ":"),
        ("hd_ring_online_slam", "HD Ring + Online SLAM Anchor", "#3b82f6", "-."),
        ("hd_ring_familiar_arena", "HD Ring + Familiar BVC Anchor", "#10b981", "-"),
    ):
        med = np.median(traces[key], axis=0)
        q25 = np.percentile(traces[key], 25, axis=0)
        q75 = np.percentile(traces[key], 75, axis=0)
        ax1.plot(steps_deg, med, label=label, color=col, linestyle=ls, linewidth=2.2)
        ax1.fill_between(steps_deg, q25, q75, color=col, alpha=0.15)
    for lap in (360, 720):
        ax1.axvline(lap, color="gray", linestyle="-.", alpha=0.45, linewidth=1.0)
    ax1.set_xlabel("Cumulative Head Rotation (degrees)")
    ax1.set_ylabel("Heading Error (degrees — lower)")
    ax1.set_title("Compass Drift Across 3 Full Rotations (1080°)", fontsize=10.5)
    ax1.set_ylim(0, max(125.0, float(np.percentile(traces["naive_gyro_integration"], 85)) * 1.1))
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Row 1 Col 2: Live HD Ring Attractor Bump + Visual Compass on Final Step
    ax2 = fig.add_subplot(2, 3, 2, projection="polar")
    ax2.set_theta_zero_location("N")
    ax2.set_theta_direction(-1)
    hd_angles = sample_vis["hd_angles"]
    hd_ring = sample_vis["hd_ring_final"]
    vis_comp = sample_vis["vis_compass_final"]
    ax2.plot(
        np.append(hd_angles, hd_angles[0]),
        np.append(hd_ring, hd_ring[0]) / max(1e-6, float(hd_ring.max())),
        color="#10b981",
        linewidth=2.4,
        label="HD Ring Bump",
    )
    if float(vis_comp.max()) > 1e-6:
        ax2.plot(
            np.append(hd_angles, hd_angles[0]),
            np.append(vis_comp, vis_comp[0]) / max(1e-6, float(vis_comp.max())),
            color="#3b82f6",
            linestyle="--",
            linewidth=1.8,
            label="BVC Visual Compass",
        )
    ax2.axvline(sample_vis["true_hd_final"], color="black", linewidth=2.0, linestyle=":", label="True Heading")
    ax2.axvline(sample_vis["naive_hd_final"], color="#ef4444", linewidth=1.6, linestyle="--", label="Naive Gyro")
    ax2.set_title("Internal HD Ring Attractor\n(Normalized Activity at 1050°)", fontsize=10.5, pad=12)
    ax2.set_yticks([0.5, 1.0])
    ax2.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.25, -0.1))

    # Row 1 Col 3: Quantitative Bar Chart (Allo 360 F1 & Top-Down Recall F1)
    ax3 = fig.add_subplot(2, 3, 3)
    keys = [
        "naive_gyro_integration",
        "hd_ring_attractor_dark",
        "hd_ring_online_slam",
        "hd_ring_familiar_arena",
        "oracle_hd_step1_ceiling",
    ]
    labels = ["Naive\nGyro", "HD Ring\n(Dark)", "HD Ring\n(SLAM)", "HD Ring\n(Familiar)", "Oracle HD\n(Ceiling)"]
    colors = ["#ef4444", "#f59e0b", "#3b82f6", "#10b981", "#64748b"]
    x = np.arange(len(keys))
    w = 0.34
    allo_f1 = [summary[k]["allo_360_f1_pct"] for k in keys]
    td_f1 = [summary[k]["novel_heading_recall_f1_pct"] for k in keys]
    ax3.bar(x - w / 2, allo_f1, w, color=colors, alpha=0.95, label="360° Allo F1 (%)")
    ax3.bar(x + w / 2, td_f1, w, color=colors, alpha=0.55, hatch="//", edgecolor="black", label="Top-Down Recall F1 (%)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.5)
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("F1 Score (% — higher)")
    ax3.set_title("Map & Recall Quality After 1080° Turn", fontsize=10.5)
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8, loc="upper left")

    # Row 2: Allocentric BVC Maps after 3 Full Rotations (GT vs Naive Gyro vs HD Ring Anchored)
    for col_idx, (key, title, cmap) in enumerate([
        ("gt_occ", "Ground-Truth 360° Arena", "Greens"),
        ("naive_bvc", "Naive Gyro BVC Map (After 1080°)\nSmeared by Compass Drift", "Reds"),
        ("anchored_bvc", "Step 2: HD Ring + Visual Anchor\nLocked Sharp After 1080°", "viridis"),
    ], start=4):
        ax = fig.add_subplot(2, 3, col_idx, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.pcolormesh(theta_edges, r_edges, sample_vis[key], cmap=cmap, vmin=0.0, vmax=1.0, shading="auto")
        ax.set_title(title, fontsize=10.5, pad=12)
        ax.set_yticks([0.4, 0.8, 1.2])
        ax.tick_params(labelsize=8)

    fig.suptitle(
        "Byrne, Becker & Burgess (2007) Step 2: Head Direction (HD) Ring Attractor + BVC Visual Anchoring",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_benchmark(
    seed: int = 7,
    episodes: int = 20,
    bias_deg_per_step: float = 3.8,
    noise_deg_per_step: float = 3.5,
) -> tuple[dict, dict[str, np.ndarray], dict]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    spec = PolarGridSpec(n_r=24, n_ang=36, r_min_m=0.15, r_max_m=1.35, sigma_r_m=0.030, sigma_ang_deg=5.0, fov_deg=56.0)

    n_laps = 3
    views_per_lap = 12
    total_steps = n_laps * views_per_lap  # 36 steps = 1080 degrees
    step_deg = 30.0
    novel_headings = [wrap_pi(math.radians(deg)) for deg in (15, 105, 195, 285)]

    sys_names = (
        "naive_gyro_integration",
        "hd_ring_attractor_dark",
        "hd_ring_online_slam",
        "hd_ring_familiar_arena",
        "oracle_hd_step1_ceiling",
    )
    per_sys = {
        k: {"final_hd_err": [], "mean_hd_err": [], "allo_f1": [], "td_f1": [], "td_ray_cm": []}
        for k in sys_names
    }
    traces = {k: np.zeros((episodes, total_steps), dtype=np.float32) for k in sys_names}
    sample_vis: dict = {}

    for ep in range(episodes):
        walls = _sample_scene_walls(rng)
        xml = _build_arena_xml(walls)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

        gt_occ, gt_rays, gt_free = _gt_allo_boundary_map_and_rays(walls, spec)

        # Render the 12 physical camera orientations once per arena (zero GT depth)
        base_ego_pts: list[np.ndarray] = []
        for k in range(views_per_lap):
            hd = wrap_pi(math.radians(k * step_deg))
            _set_head_direction(model, data, hd)
            renderer.update_scene(data, camera="left_cam")
            l_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="right_cam")
            r_rgb = renderer.render().copy()
            base_ego_pts.append(_stereo_rgb_to_ego_boundary_points(l_rgb, r_rgb))
        renderer.close()

        # Sample a realistic gyro bias (fixed sign/magnitude per episode) + per-step noise
        ep_bias_rad = rng.choice((-1.0, 1.0)) * math.radians(bias_deg_per_step * rng.uniform(0.85, 1.15))
        omega_true_rad = math.radians(step_deg)

        # Instantiate all 5 systems cleanly at initial heading = 0.0
        sys_naive = BBBEgoAlloStep1(spec=spec, write_alpha=0.65)
        naive_hd = 0.0
        sys_dark = BBBEgoAlloStep2(spec=spec, n_hd=72, write_alpha=0.65, use_visual_anchor=False)
        sys_slam = BBBEgoAlloStep2(spec=spec, n_hd=72, write_alpha=0.65, use_visual_anchor=True, vis_anchor_gain=0.65)
        sys_fam = BBBEgoAlloStep2(spec=spec, n_hd=72, write_alpha=0.65, use_visual_anchor=True, vis_anchor_gain=0.72)
        sys_oracle = BBBEgoAlloStep1(spec=spec, write_alpha=0.65)

        sys_dark.reset(0.0)
        sys_slam.reset(0.0)
        sys_fam.reset(0.0)

        # For `hd_ring_familiar_arena` (BBB 2007 familiar-room paradigm): pre-populate
        # allocentric BVC memory with one clean prior exploration lap, then test 3 noisy laps!
        for k in range(views_per_lap):
            sys_oracle.observe(base_ego_pts[k], wrap_pi(math.radians(k * step_deg)))
        sys_fam.bvc.activity = sys_oracle.bvc.activity.copy()
        sys_fam.bvc.angle_observed = sys_oracle.bvc.angle_observed.copy()
        sys_oracle.reset()

        for step in range(total_steps):
            true_hd = wrap_pi(math.radians(step * step_deg))
            pts = base_ego_pts[step % views_per_lap]
            # Add slight realistic 3D sensor jitter on revisited laps so anchoring isn't trivial
            if step >= views_per_lap and len(pts) > 0:
                pts = pts + np_rng.normal(0.0, 0.012, size=pts.shape).astype(np.float32)

            if step == 0:
                omega_meas = 0.0
            else:
                omega_meas = omega_true_rad + ep_bias_rad + math.radians(rng.gauss(0.0, noise_deg_per_step))

            # 1) Naive gyro dead reckoning
            naive_hd = wrap_pi(naive_hd + omega_meas)
            sys_naive.observe(pts, naive_hd)

            # 2) HD Ring Attractor (Dark — visual anchor OFF)
            out_dark = sys_dark.observe(pts, omega_rad_s=omega_meas, dt_s=1.0)

            # 3) HD Ring Attractor + Online SLAM Visual Anchor (starts from EMPTY map!)
            out_slam = sys_slam.observe(pts, omega_rad_s=omega_meas, dt_s=1.0, update_map=True)

            # 4) HD Ring Attractor + Familiar BVC Visual Anchor (BBB 2007 familiar arena)
            out_fam = sys_fam.observe(pts, omega_rad_s=omega_meas, dt_s=1.0, update_map=True)

            # 5) Oracle HD (Step 1 ceiling)
            sys_oracle.observe(pts, true_hd)

            # Record heading errors (deg)
            traces["naive_gyro_integration"][ep, step] = math.degrees(abs(wrap_pi(naive_hd - true_hd)))
            traces["hd_ring_attractor_dark"][ep, step] = math.degrees(abs(wrap_pi(float(out_dark["hd_est_rad"]) - true_hd)))
            traces["hd_ring_online_slam"][ep, step] = math.degrees(abs(wrap_pi(float(out_slam["hd_est_rad"]) - true_hd)))
            traces["hd_ring_familiar_arena"][ep, step] = math.degrees(abs(wrap_pi(float(out_fam["hd_est_rad"]) - true_hd)))
            traces["oracle_hd_step1_ceiling"][ep, step] = 0.0

        # Score final 360-degree Allocentric BVC maps & Novel-Heading Top-Down Recall
        models_map = {
            "naive_gyro_integration": sys_naive,
            "hd_ring_attractor_dark": sys_dark,
            "hd_ring_online_slam": sys_slam,
            "hd_ring_familiar_arena": sys_fam,
            "oracle_hd_step1_ceiling": sys_oracle,
        }
        for name, mod in models_map.items():
            per_sys[name]["final_hd_err"].append(float(traces[name][ep, -1]))
            per_sys[name]["mean_hd_err"].append(float(np.mean(traces[name][ep])))
            bvc_bin = (mod.bvc.activity >= 0.48).astype(np.float32)
            sc = _score_binary_map(bvc_bin, gt_occ, gt_free)
            per_sys[name]["allo_f1"].append(sc["f1"])

            for q_hd in novel_headings:
                c, s = math.cos(q_hd), math.sin(q_hd)
                q_walls = [
                    {
                        "center": (w["center"][0] * c - w["center"][1] * s, w["center"][0] * s + w["center"][1] * c),
                        "size_xy": w["size_xy"],
                        "yaw_rad": w["yaw_rad"] + q_hd,
                    }
                    for w in walls
                ]
                gt_ego_occ, gt_ego_rays, gt_ego_free = _gt_allo_boundary_map_and_rays(q_walls, spec)
                pw_td = mod.recall_egocentric(q_hd)
                sc_td = _score_binary_map((pw_td >= 0.48).astype(np.float32), gt_ego_occ, gt_ego_free)
                per_sys[name]["td_f1"].append(sc_td["f1"])
                ray_err = _ray_error_cm(sys_oracle.extract_ray_distances(pw_td, thresh=0.48), gt_ego_rays)
                if ray_err is not None:
                    per_sys[name]["td_ray_cm"].append(ray_err)

        if ep == 0:
            sample_vis = {
                "spec": spec,
                "gt_occ": gt_occ,
                "naive_bvc": sys_naive.bvc.activity.copy(),
                "anchored_bvc": sys_fam.bvc.activity.copy(),
                "hd_angles": sys_fam.hd_ring.preferred_hd.copy(),
                "hd_ring_final": sys_fam.hd_ring.activity.copy(),
                "vis_compass_final": sys_fam.last_vis_compass.copy(),
                "true_hd_final": wrap_pi(math.radians((total_steps - 1) * step_deg)),
                "naive_hd_final": naive_hd,
            }

    summary = {}
    for name in sys_names:
        m = per_sys[name]
        summary[name] = {
            "final_hd_err_deg": round(statistics.median(m["final_hd_err"]), 2),
            "mean_hd_err_deg": round(statistics.mean(m["mean_hd_err"]), 2),
            "allo_360_f1_pct": round(100.0 * statistics.mean(m["allo_f1"]), 2),
            "novel_heading_recall_f1_pct": round(100.0 * statistics.mean(m["td_f1"]), 2),
            "novel_heading_ray_err_cm": round(statistics.median(m["td_ray_cm"]), 2) if m["td_ray_cm"] else None,
        }

    report = {
        "experiment": "bbb_step2_hd_ring_attractor",
        "simulator": "mujoco",
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "episodes": episodes,
        "total_rotation_deg": total_steps * step_deg,
        "gyro_bias_deg_per_step": bias_deg_per_step,
        "gyro_noise_deg_per_step": noise_deg_per_step,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": summary,
    }
    return report, traces, sample_vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", type=str, default="spatial_memory/results/bbb-step2-hd-ring-attractor.json")
    ap.add_argument("--png", type=str, default="spatial_memory/results/bbb-step2-hd-ring-attractor.png")
    args = ap.parse_args()

    report, traces, sample_vis = run_benchmark(seed=args.seed, episodes=args.episodes)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    _save_diagnostic_figure(Path(args.png), traces, sample_vis, report["results"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
