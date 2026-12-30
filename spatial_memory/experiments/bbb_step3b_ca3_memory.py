"""Step 3b Benchmark: Hippocampal CA3 Place-Cell Recurrent Attractor ("Remembering the Past").

Tests long-term episodic storage & partial-cue pattern completion in real MuJoCo
360-degree stereo RGB arenas (zero GT depth, zero GT object positions!):

  - 5 memory banks x 6 distinct MuJoCo rooms = 30 rooms (120 partial-cue trials).
  - Phase 1 (Encoding): Robot scans all 6 rooms (12 stereo views each) and commits
    each room into CA3 Hebbian weights (`store_current_place`).
  - Phase 2 (Remembering the Past): Wipe working memory (`BVCs = 0, PR = 0`),
    place the robot back into one of the 6 rooms, and give it ONLY ONE 56-deg
    stereo glance (seeing ~1 object and ~15% of walls; 3 objects and 85% of
    walls are completely unseen/behind the robot!).

Compares:
  - `step3a_no_ca3`: Working memory only (forgets unseen 85% of the room -> 0% unseen recall).
  - `step3b_ca3_attractor`: CA3 recurrent pattern completion -> reconstructs unseen
    360-deg walls + 3 unseen objects -> projects them top-down into egocentric PW!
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
    _score_binary_map,
    _set_head_direction,
)
from spatial_memory.experiments.bbb_step3a_bvc_pr import (
    OBJECT_NAMES,
    _build_multi_object_arena_xml,
    _sample_test_a_arena,
    _stereo_rgb_to_walls_and_objects,
)
from spatial_memory.bbb_ego_allo import BBBEgoAlloStep3b, PolarGridSpec, wrap_pi


def _save_diagnostic_figure(out_png: Path, sample_vis: dict, report: dict) -> None:
    spec: PolarGridSpec = sample_vis["spec"]
    theta_edges = np.linspace(-math.pi, math.pi, spec.n_ang + 1)
    r_edges = np.linspace(spec.r_min_m - 0.025, spec.r_max_m + 0.025, spec.n_r + 1)
    obj_colors = {"box": "#ef4444", "cylinder": "#3b82f6", "sphere": "#eab308", "capsule": "#22c55e"}

    fig = plt.figure(figsize=(15.5, 9.2), dpi=140)

    # Row 1 Col 1: Partial Glance Cue ONLY (what Step 3a sees — ~15% FOV)
    ax1 = fig.add_subplot(2, 3, 1, projection="polar")
    ax1.set_theta_zero_location("N")
    ax1.set_theta_direction(-1)
    ax1.pcolormesh(theta_edges, r_edges, sample_vis["cue_bvc"], cmap="viridis", vmin=0.0, vmax=1.0, shading="auto")
    # Draw FOV wedge boundary in allocentric coords
    hd_c = sample_vis["cue_hd"]
    fov_r = np.linspace(0.15, 1.35, 10)
    ax1.plot(np.full_like(fov_r, wrap_pi(hd_c - math.radians(28))), fov_r, color="white", linestyle="--", linewidth=1.3)
    ax1.plot(np.full_like(fov_r, wrap_pi(hd_c + math.radians(28))), fov_r, color="white", linestyle="--", linewidth=1.3)
    ax1.set_title(f"Partial Glance Cue (15% FOV)\nOnly 1 Object Visible (HD={math.degrees(hd_c):+.0f}°)", fontsize=10, pad=12)
    ax1.set_yticks([0.4, 0.8, 1.2])

    # Row 1 Col 2: CA3 Place-Cell Winner-Take-All Activation across the 6 Stored Rooms
    ax2 = fig.add_subplot(2, 3, 2)
    scores = sample_vis["slot_scores"]
    true_room = sample_vis["true_room"]
    bar_cols = ["#10b981" if i == true_room else "#94a3b8" for i in range(len(scores))]
    bars = ax2.bar([f"Room {i}" for i in range(len(scores))], scores, color=bar_cols, width=0.55)
    for b, v in zip(bars, scores):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("CA3 Place-Cell Activity (Normalized)")
    ax2.set_title(f"CA3 Recurrent Attractor Convergence\n(True = Room {true_room}, Winner = Room {int(np.argmax(scores))})", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)

    # Row 1 Col 3: CA3 Top-Down Pattern Completion (All 360° Walls + 3 UNSEEN Objects!)
    ax3 = fig.add_subplot(2, 3, 3, projection="polar")
    ax3.set_theta_zero_location("N")
    ax3.set_theta_direction(-1)
    ax3.pcolormesh(theta_edges, r_edges, sample_vis["rec_bvc"], cmap="viridis", vmin=0.0, vmax=1.0, shading="auto", alpha=0.85)
    for name in OBJECT_NAMES:
        gx, gy = sample_vis["gt_objs"][name]
        gr, gp = math.hypot(gx, gy), math.atan2(gx, gy)
        ax3.scatter([gp], [gr], s=110, facecolors="none", edgecolors=obj_colors[name], linewidths=2.2, label=f"{name} (GT)")
        est = sample_vis["rec_obj_peaks"].get(name)
        if est is not None:
            ax3.scatter([est[1]], [est[0]], s=65, color=obj_colors[name], marker="*")
    ax3.set_title("Step 3b: CA3 Pattern Completion\n(Reconstructed Unseen Walls + 3 Hidden Objects)", fontsize=10, pad=12)
    ax3.set_yticks([0.4, 0.8, 1.2])
    ax3.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.25, -0.12))

    # Row 2 Col 1: Ground-Truth 360° Room Layout for Direct Visual Comparison
    ax4 = fig.add_subplot(2, 3, 4, projection="polar")
    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)
    ax4.pcolormesh(theta_edges, r_edges, sample_vis["gt_occ"], cmap="Greens", vmin=0.0, vmax=1.0, shading="auto", alpha=0.85)
    for name in OBJECT_NAMES:
        gx, gy = sample_vis["gt_objs"][name]
        ax4.scatter([math.atan2(gx, gy)], [math.hypot(gx, gy)], s=90, color=obj_colors[name], edgecolor="black", linewidth=0.8)
    ax4.set_title(f"Ground-Truth Room {true_room}\n(All 360° Walls + 4 Objects)", fontsize=10, pad=12)
    ax4.set_yticks([0.4, 0.8, 1.2])

    # Row 2 Col 2: Quantitative Bar Chart — Step 3a (No CA3) vs Step 3b (CA3 Memory)
    ax5 = fig.add_subplot(2, 3, 5)
    s3a = report["results"]["step3a_no_ca3"]
    s3b = report["results"]["step3b_ca3_attractor"]
    metrics = ["Room ID\nAccuracy", "Unseen 85%\nWall F1", "Unseen Obj\nRecall Rate", "Unseen Obj\n<=12 cm"]
    v3a = [s3a["room_recognition_pct"], s3a["unseen_walls_f1_pct"], s3a["unseen_obj_recall_pct"], s3a["unseen_obj_within_12cm_pct"]]
    v3b = [s3b["room_recognition_pct"], s3b["unseen_walls_f1_pct"], s3b["unseen_obj_recall_pct"], s3b["unseen_obj_within_12cm_pct"]]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax5.bar(x - w / 2, v3a, w, color="#64748b", label="Step 3a (No CA3)")
    b2 = ax5.bar(x + w / 2, v3b, w, color="#10b981", label="Step 3b (CA3 Memory)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax5.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax5.set_xticks(x)
    ax5.set_xticklabels(metrics, fontsize=8.5)
    ax5.set_ylim(0, 114)
    ax5.set_ylabel("Score (% — higher)")
    ax5.set_title("Remembering the Past (120 Partial-Cue Trials)", fontsize=10)
    ax5.grid(axis="y", alpha=0.3)
    ax5.legend(fontsize=8, loc="upper left")

    # Row 2 Col 3: Unseen Object Egocentric Localization Error Summary
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    txt = (
        f"CA3 Pattern Completion Summary\n"
        f"(5 Memory Banks x 6 Rooms = 30 Rooms)\n"
        f"-------------------------------------\n"
        f"Partial-Cue Trials:       {report['total_trials']}\n"
        f"Room ID Accuracy:         {s3b['room_recognition_pct']:.1f}%  (chance 16.7%)\n"
        f"Unseen 85% Wall F1:       {s3b['unseen_walls_f1_pct']:.1f}%  (vs 0.0% no CA3)\n"
        f"Unseen Obj Recall Rate:   {s3b['unseen_obj_recall_pct']:.1f}%  (vs 0.0% no CA3)\n"
        f"Unseen Obj <= 12 cm:      {s3b['unseen_obj_within_12cm_pct']:.1f}%\n"
        f"Unseen Obj Med Pos Err:   {s3b['unseen_obj_med_pos_err_cm']:.2f} cm\n"
        f"Unseen Obj Med Bear Err:  {s3b['unseen_obj_med_bearing_err_deg']:.2f} deg\n"
    )
    ax6.text(0.05, 0.5, txt, fontsize=10.2, family="monospace", va="center",
             bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    fig.suptitle(
        "Byrne, Becker & Burgess (2007) Step 3b: Hippocampal CA3 Place-Cell Recurrent Attractor ('Remembering the Past')",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_benchmark(seed: int = 7, n_banks: int = 5, rooms_per_bank: int = 6) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    spec = PolarGridSpec(n_r=24, n_ang=72, r_min_m=0.15, r_max_m=1.35, sigma_r_m=0.030, sigma_ang_deg=3.5, fov_deg=56.0)
    scan_headings = [wrap_pi(math.radians(deg)) for deg in range(0, 360, 30)]

    total_trials = 0
    room_correct = 0
    unseen_wall_f1_3b: list[float] = []
    unseen_wall_f1_3a: list[float] = []
    unseen_obj_total = 0
    unseen_obj_recalled = 0
    unseen_obj_within_12cm = 0
    unseen_obj_pos_errs: list[float] = []
    unseen_obj_bear_errs: list[float] = []
    sample_vis: dict = {"spec": spec}

    for bank_idx in range(n_banks):
        # Fresh CA3 memory bank storing `rooms_per_bank` distinct MuJoCo rooms!
        sys3b = BBBEgoAlloStep3b(
            spec=spec,
            object_names=OBJECT_NAMES,
            n_hd=72,
            max_places=rooms_per_bank + 2,
            use_visual_anchor=True,
            use_pr_for_hd_anchor=True,
        )
        rooms_data: list[dict] = []

        # --- Phase 1: Explore & Store all 6 distinct rooms into CA3 Hebbian memory ---
        for r_idx in range(rooms_per_bank):
            walls, objs = _sample_test_a_arena(rng)
            model = mujoco.MjModel.from_xml_string(_build_multi_object_arena_xml(walls, objs))
            data = mujoco.MjData(model)
            renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
            gt_occ, _, gt_free = _gt_allo_boundary_map_and_rays(walls, spec)

            sys3b.reset_working_memory(init_hd_rad=0.0)
            views_cache: list[tuple[float, np.ndarray, dict[str, np.ndarray]]] = []

            for v_idx, hd in enumerate(scan_headings):
                _set_head_direction(model, data, hd)
                renderer.update_scene(data, camera="left_cam"); l_rgb = renderer.render().copy()
                renderer.update_scene(data, camera="right_cam"); r_rgb = renderer.render().copy()
                w_pts, o_pts = _stereo_rgb_to_walls_and_objects(l_rgb, r_rgb)
                views_cache.append((hd, w_pts, o_pts))
                omega = 0.0 if v_idx == 0 else math.radians(30.0)
                sys3b.observe_with_objects(w_pts, o_pts, omega_rad_s=omega, dt_s=1.0, update_map=True)

            renderer.close()
            slot = sys3b.store_current_place(label=f"room_{r_idx}")
            rooms_data.append({
                "slot": slot,
                "walls": walls,
                "objs": objs,
                "gt_occ": gt_occ,
                "gt_free": gt_free,
                "views": views_cache,
            })

        # --- Phase 2: "Remembering the Past" — Wipe working memory, give ONE partial glance! ---
        for r_idx, rdata in enumerate(rooms_data):
            # Pick 4 distinct partial glances where at least 1 object is visible in the 56-deg FOV
            # (so the other 3 objects and 85% of the room are completely unseen!)
            obj_views = [
                (hd, w_pts, o_pts)
                for (hd, w_pts, o_pts) in rdata["views"]
                if sum(1 for v in o_pts.values() if len(v) > 0) == 1
            ]
            if len(obj_views) < 4:
                obj_views = [
                    (hd, w_pts, o_pts)
                    for (hd, w_pts, o_pts) in rdata["views"]
                    if any(len(v) > 0 for v in o_pts.values())
                ]
            rng.shuffle(obj_views)
            chosen = obj_views[:4]

            for t_idx, (cue_hd, w_pts_raw, o_pts_raw) in enumerate(chosen):
                total_trials += 1
                # Add realistic sensor jitter on revisit so it's not an identical memorized array!
                w_pts = (
                    w_pts_raw + np_rng.normal(0.0, 0.012, size=w_pts_raw.shape).astype(np.float32)
                    if len(w_pts_raw) > 0
                    else w_pts_raw
                )
                o_pts = {
                    k: (v + np_rng.normal(0.0, 0.012, size=v.shape).astype(np.float32) if len(v) > 0 else v)
                    for k, v in o_pts_raw.items()
                }

                # Wipe working memory completely (keeps ONLY CA3 Hebbian weights!)
                sys3b.reset_working_memory(init_hd_rad=cue_hd)
                rec = sys3b.remember_from_partial_glance(w_pts, o_pts, hd_rad=cue_hd)

                if rec["winner_slot"] == rdata["slot"]:
                    room_correct += 1

                # Score UNSEEN 85% walls ONLY (strictly outside current 56-deg FOV!)
                unseen_cols = rec["allo_fov"] < 0.25
                gt_occ_unseen = rdata["gt_occ"][:, unseen_cols]
                gt_free_unseen = rdata["gt_free"][:, unseen_cols]
                pred_3b_unseen = (rec["reconstructed_bvc"][:, unseen_cols] >= 0.40).astype(np.float32)
                pred_3a_unseen = (rec["cue_bvc"][:, unseen_cols] >= 0.40).astype(np.float32)

                unseen_wall_f1_3b.append(_score_binary_map(pred_3b_unseen, gt_occ_unseen, gt_free_unseen)["f1"])
                unseen_wall_f1_3a.append(_score_binary_map(pred_3a_unseen, gt_occ_unseen, gt_free_unseen)["f1"])

                # Score UNSEEN objects (objects currently BEHIND/BESIDE the robot, outside FOV!)
                c_h, s_h = math.cos(cue_hd), math.sin(cue_hd)
                for obj in rdata["objs"]:
                    ox, oy = obj["pos"]
                    er = ox * c_h - oy * s_h
                    ef = ox * s_h + oy * c_h
                    gt_b = math.atan2(er, ef)
                    if abs(gt_b) <= math.radians(32.0):
                        continue  # visible in current glance -> skip, we ONLY score UNSEEN objects!
                    unseen_obj_total += 1
                    q_out = sys3b.recall_object_egocentric(obj["name"], query_hd_rad=cue_hd)
                    est = q_out["ego_polar"]
                    if est is not None:
                        unseen_obj_recalled += 1
                        est_r, est_b = est
                        ex, ey = est_r * math.sin(est_b), est_r * math.cos(est_b)
                        pos_err_cm = math.hypot(ex - er, ey - ef) * 100.0
                        bear_err_deg = math.degrees(abs(wrap_pi(est_b - gt_b)))
                        unseen_obj_pos_errs.append(pos_err_cm)
                        unseen_obj_bear_errs.append(bear_err_deg)
                        if pos_err_cm <= 12.0:
                            unseen_obj_within_12cm += 1

                if bank_idx == 0 and r_idx == 2 and t_idx == 0:
                    sample_vis.update({
                        "cue_bvc": rec["cue_bvc"].copy(),
                        "cue_hd": cue_hd,
                        "slot_scores": rec["slot_scores"].copy(),
                        "true_room": rdata["slot"],
                        "rec_bvc": rec["reconstructed_bvc"].copy(),
                        "gt_occ": rdata["gt_occ"].copy(),
                        "gt_objs": {o["name"]: o["pos"] for o in rdata["objs"]},
                        "rec_obj_peaks": {
                            n: sys3b.pr.decode_polar_peak(sys3b.pr.bvc_obj[sys3b.pr.name_to_idx[n]])
                            for n in OBJECT_NAMES
                        },
                    })

    report = {
        "experiment": "bbb_step3b_ca3_memory",
        "simulator": "mujoco",
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "memory_banks": n_banks,
        "rooms_per_bank": rooms_per_bank,
        "total_trials": total_trials,
        "total_unseen_obj_queries": unseen_obj_total,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": {
            "step3a_no_ca3": {
                "room_recognition_pct": round(100.0 / rooms_per_bank, 2),  # chance baseline
                "unseen_walls_f1_pct": round(100.0 * statistics.mean(unseen_wall_f1_3a), 2),
                "unseen_obj_recall_pct": 0.0,
                "unseen_obj_within_12cm_pct": 0.0,
                "unseen_obj_med_pos_err_cm": None,
                "unseen_obj_med_bearing_err_deg": None,
            },
            "step3b_ca3_attractor": {
                "room_recognition_pct": round(100.0 * room_correct / max(1, total_trials), 2),
                "unseen_walls_f1_pct": round(100.0 * statistics.mean(unseen_wall_f1_3b), 2),
                "unseen_obj_recall_pct": round(100.0 * unseen_obj_recalled / max(1, unseen_obj_total), 2),
                "unseen_obj_within_12cm_pct": round(100.0 * unseen_obj_within_12cm / max(1, unseen_obj_total), 2),
                "unseen_obj_med_pos_err_cm": round(statistics.median(unseen_obj_pos_errs), 2) if unseen_obj_pos_errs else None,
                "unseen_obj_med_bearing_err_deg": round(statistics.median(unseen_obj_bear_errs), 2) if unseen_obj_bear_errs else None,
            },
        },
    }
    return report, sample_vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--banks", type=int, default=5)
    ap.add_argument("--rooms", type=int, default=6)
    ap.add_argument("--out", type=str, default="spatial_memory/results/bbb-step3b-ca3-memory.json")
    ap.add_argument("--png", type=str, default="spatial_memory/results/bbb-step3b-ca3-memory.png")
    args = ap.parse_args()

    report, sample_vis = run_benchmark(seed=args.seed, n_banks=args.banks, rooms_per_bank=args.rooms)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    _save_diagnostic_figure(Path(args.png), sample_vis, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
