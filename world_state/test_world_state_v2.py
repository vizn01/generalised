"""Controlled 8-Axis Local Benchmark: WorldState v1 vs. WorldState v2 (Kahneman Object Files).

Runs BOTH `WorldState v1` (closed-set class-centroid EgoAllo) and `WorldState v2`
(geometry-first 3D instance clustering + Kahneman Object Files + open-set unknown
obstacles + metric 3D bounding boxes + ON_TOP_OF support + 1.5s collision rollout)
on the EXACT SAME 32 architecture-independent MuJoCo 3D stereo episodes across all
8 diagnostic axes (`world_state/embodied_diagnostic.py`).

Uses a strict deterministic Symbolic Verifier that reads ONLY the emitted world-state
JSON (zero GT leakage!) to score all 32 tasks cleanly in ~35s on Apple M2 MPS,
isolating World-State perception accuracy before running System 2 (Qwen3-4B) on Colab.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import torch

from world_state.embodied_diagnostic import (
    AXES,
    GRIPPER_MAX_JAW_M,
    ROBOT_BASE_W,
    ROBOT_MAX_REACH_M,
    FrozenVisionPerception,
    build_diagnostic_episodes,
    render_probe_train_split,
    render_stereo_frame,
)
from world_state.world_state_v2 import GeometryFirst3DDetector, WorldStateV2


def symbolic_answer_from_state(ep: dict, state: dict) -> str:
    """Strictly read ONLY the emitted world-state JSON to answer the episode question.

    Returns 'UNKNOWN' whenever the required field is absent from `state` (exactly
    matching how an honest System 2 LLM must abstain when perception lacks a signal!).
    """
    eid = ep["id"]
    objs = state.get("objects", [])

    # Axis 1 & 8: Metric 3D spatial (closest object to camera, pairwise distance < 25 cm)
    if eid in ("axis1_1", "axis1_2", "axis8_1", "axis8_2"):
        if not objs:
            return "UNKNOWN"
        cam_p = state["camera_pose"]["pos_w"]
        best = min(objs, key=lambda o: o.get("dist_to_camera_m", math.dist(o["world_xyz_m"], cam_p)))
        return best["class"]

    if eid in ("axis1_3", "axis1_4", "axis8_3", "axis8_4"):
        c1, c2 = ("box", "cylinder") if eid.startswith("axis1") else ("sphere", "capsule")
        o1 = next((o for o in objs if o["class"] == c1), None)
        o2 = next((o for o in objs if o["class"] == c2), None)
        if not o1 or not o2:
            return "UNKNOWN"
        return "YES" if math.dist(o1["world_xyz_m"], o2["world_xyz_m"]) < 0.25 else "NO"

    # Axis 2: Out-of-view turn direction & allocentric world relation
    if eid in ("axis2_1", "axis2_2"):
        sph = next((o for o in objs if o["class"] == "sphere"), None)
        if not sph:
            return "UNKNOWN"
        return "RIGHT" if sph["ego_bearing_deg"] >= 0 else "LEFT"

    if eid in ("axis2_3", "axis2_4"):
        bx = next((o for o in objs if o["class"] == "box"), None)
        cp = next((o for o in objs if o["class"] == "capsule"), None)
        if not bx or not cp:
            return "UNKNOWN"
        return "WEST_OF" if bx["world_xyz_m"][0] < cp["world_xyz_m"][0] else "EAST_OF"

    # Axis 3: Multi-instance counting
    if eid == "axis3_1":
        return str(sum(1 for o in objs if o["class"] == "box"))
    if eid == "axis3_2":
        return str(sum(1 for o in objs if o["class"] == "sphere"))
    if eid in ("axis3_3", "axis3_4"):
        cnt = sum(1 for o in objs if o["class"] == "cylinder")
        return "YES" if cnt >= 2 else "NO"

    # Axis 4: Dynamic motion & 1.5s collision prediction
    if eid in ("axis4_1", "axis4_2"):
        if not objs or "speed_mps" not in objs[0]:
            return "UNKNOWN"
        movers = [o for o in objs if o.get("speed_mps", 0.0) > 0.05]
        if not movers:
            return "NONE"
        return max(movers, key=lambda o: o["speed_mps"])["class"]

    if eid in ("axis4_3", "axis4_4"):
        if "predicted_collisions_1_5s" in state:
            cols = state["predicted_collisions_1_5s"]
            hit = any(
                (c["mover_class"] == "cylinder" and c["target_class"] == "box")
                or (c["mover_class"] == "box" and c["target_class"] == "cylinder")
                for c in cols
            )
            return "YES" if hit else "NO"
        # Fallback for Oracle GT (which has `vel_xyz_mps` + `size_xyz_m` but not precomputed collisions)
        cyl = next((o for o in objs if o["class"] == "cylinder"), None)
        bx = next((o for o in objs if o["class"] == "box"), None)
        if not cyl or not bx or "vel_xyz_mps" not in cyl:
            return "UNKNOWN"
        r_sum = 0.5 * max(cyl["size_xyz_m"][:2]) + 0.5 * max(bx["size_xyz_m"][:2]) + 0.01
        for step in range(1, 31):
            t = step * 0.05
            cx = cyl["world_xyz_m"][0] + cyl["vel_xyz_mps"][0] * t
            cy = cyl["world_xyz_m"][1] + cyl["vel_xyz_mps"][1] * t
            if math.hypot(cx - bx["world_xyz_m"][0], cy - bx["world_xyz_m"][1]) <= r_sum:
                return "YES"
        return "NO"

    # Axis 5: Vertical 3D stacking & support consequences
    if eid in ("axis5_1", "axis5_2"):
        if "relations_support" not in state:
            return "UNKNOWN"
        id_to_cls = {o["id"]: o["class"] for o in objs}
        stacked = any(
            rel[1] == "ON_TOP_OF" and id_to_cls.get(rel[0]) == "sphere" and id_to_cls.get(rel[2]) == "box"
            for rel in state["relations_support"]
        )
        return "YES" if stacked else "NO"

    if eid in ("axis5_3", "axis5_4"):
        if "relations_support" not in state:
            return "UNKNOWN"
        id_to_cls = {o["id"]: o["class"] for o in objs}
        has_top = any(rel[1] == "ON_TOP_OF" and id_to_cls.get(rel[2]) == "box" for rel in state["relations_support"])
        return "YES" if has_top else "NO"

    # Axis 6: Physical size affordance (11 cm jaw) & unknown obstacle detection
    if eid in ("axis6_1", "axis6_2"):
        target_cls = "cylinder" if eid == "axis6_1" else "box"
        t_obj = next((o for o in objs if o["class"] == target_cls), None)
        if not t_obj or "min_grasp_width_m" not in t_obj:
            return "UNKNOWN"
        return "YES" if t_obj["min_grasp_width_m"] <= GRIPPER_MAX_JAW_M else "NO"

    if eid in ("axis6_3", "axis6_4"):
        if "has_unknown_obstacle" in state:
            return "YES" if state["has_unknown_obstacle"] else "NO"
        # Oracle GT check
        std = {"box", "cylinder", "sphere", "capsule"}
        if any("size_xyz_m" in o for o in objs):
            return "YES" if any(o["class"] not in std for o in objs) else "NO"
        return "UNKNOWN"

    # Axis 7: Arm reachability (0.72 m) & straight-line clearance
    if eid in ("axis7_1", "axis7_2"):
        sph = next((o for o in objs if o["class"] == "sphere"), None)
        if not sph:
            return "UNKNOWN"
        d = sph.get("dist_to_robot_base_m", math.dist(sph["world_xyz_m"], ROBOT_BASE_W))
        return "YES" if d <= ROBOT_MAX_REACH_M else "NO"

    if eid in ("axis7_3", "axis7_4"):
        sph = next((o for o in objs if o["class"] == "sphere"), None)
        if not sph:
            return "UNKNOWN"
        if "straight_path_blocked_by" in sph:
            return "NO" if len(sph["straight_path_blocked_by"]) > 0 else "YES"
        # Oracle GT geometry check
        p0 = (ROBOT_BASE_W[0], ROBOT_BASE_W[1])
        p1 = (sph["world_xyz_m"][0], sph["world_xyz_m"][1])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg2 = dx * dx + dy * dy
        for other in objs:
            if other["id"] == sph["id"]:
                continue
            r = 0.5 * max(other.get("size_xyz_m", [0.10, 0.10, 0.10])[:2]) + 0.02
            cx, cy = other["world_xyz_m"][0], other["world_xyz_m"][1]
            t = ((cx - p0[0]) * dx + (cy - p0[1]) * dy) / max(1e-9, seg2)
            if 0.05 < t < 0.95 and math.hypot(cx - (p0[0] + t * dx), cy - (p0[1] + t * dy)) <= r:
                return "NO"
        return "YES"

    return "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_reg4_dinov2.lvd142m")
    parser.add_argument("--indices", type=int, nargs=3, default=[3, 7, 11])
    parser.add_argument("--train-scenes", type=int, default=48)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    t0 = time.perf_counter()

    train_ds = render_probe_train_split(n_scenes=args.train_scenes, seed=100)
    vp = FrozenVisionPerception(args.backbone, args.indices, device)
    vp.fit_probes(train_ds, seed=7)

    det_v2 = GeometryFirst3DDetector(vp)
    det_v2.calibrate_open_set_prototypes(train_ds)

    episodes = build_diagnostic_episodes()
    modes = ("world_state_v1", "world_state_v2", "oracle_gt")
    scores = {m: {ax: [0, 0] for ax in AXES} for m in modes}
    failures_v2 = []
    v2_3d_errs = {ax: [] for ax in AXES}
    v2_count_ok = {ax: [0, 0] for ax in AXES}

    for ep in episodes:
        # 1) v1 & oracle_gt
        st_v1, _ = vp.run_episode_state(ep, "ours_full_perception")
        st_ora, _ = vp.run_episode_state(ep, "oracle_gt")

        # 2) WorldState v2 (Kahneman Object Files + Geometry-First 3D!)
        ws2 = WorldStateV2(dt=0.10)
        for t, (objs, pose, pitch, ood) in enumerate(ep["frames"]):
            fr = render_stereo_frame(objs, pose, pitch_down_deg=pitch, ood=ood, with_gt=False)
            dets = det_v2.detect_frame(fr)
            ws2.update(dets, pose, frame_idx=t)
        st_v2 = ws2.to_llm_json(ep["final_pose"])

        # Measure v2 3D center accuracy & instance count match
        v2_count_ok[ep["axis"]][0] += int(len(st_v2["objects"]) == len(ep["final_objects"]))
        v2_count_ok[ep["axis"]][1] += 1
        for o in st_v2["objects"]:
            d_min = min(math.dist(o["world_xyz_m"], gt.pos) for gt in ep["final_objects"])
            v2_3d_errs[ep["axis"]].append(d_min * 100.0)

        for m, st in (("world_state_v1", st_v1), ("world_state_v2", st_v2), ("oracle_gt", st_ora)):
            pred = symbolic_answer_from_state(ep, st)
            ok = pred == ep["expected"]
            scores[m][ep["axis"]][0] += int(ok)
            scores[m][ep["axis"]][1] += 1
            if m == "world_state_v2" and not ok:
                failures_v2.append({
                    "id": ep["id"], "axis": ep["axis"], "expected": ep["expected"], "pred": pred,
                    "class_counts": st_v2["class_counts"],
                    "support": st_v2["relations_support"],
                    "collisions": st_v2["predicted_collisions_1_5s"],
                    "objects": [
                        {
                            "id": o["id"], "xyz": o["world_xyz_m"], "sz": o["size_xyz_m"],
                            "grasp_w": o["min_grasp_width_m"], "spd": o["speed_mps"], "blk": o["straight_path_blocked_by"],
                        }
                        for o in st_v2["objects"]
                    ],
                })

    axis_summary = {}
    for ax in AXES:
        axis_summary[ax] = {
            "v1_pct": round(100.0 * scores["world_state_v1"][ax][0] / scores["world_state_v1"][ax][1], 1),
            "v2_pct": round(100.0 * scores["world_state_v2"][ax][0] / scores["world_state_v2"][ax][1], 1),
            "oracle_pct": round(100.0 * scores["oracle_gt"][ax][0] / scores["oracle_gt"][ax][1], 1),
            "v2_count_match": f"{v2_count_ok[ax][0]}/{v2_count_ok[ax][1]}",
            "v2_med_3d_err_cm": round(statistics.median(v2_3d_errs[ax]), 2) if v2_3d_errs[ax] else None,
        }

    overall = {}
    for m in modes:
        c = sum(scores[m][ax][0] for ax in AXES)
        n = sum(scores[m][ax][1] for ax in AXES)
        overall[m] = {"correct": c, "total": n, "accuracy_pct": round(100.0 * c / n, 1)}

    payload = {
        "backbone": args.backbone,
        "device": str(device),
        "cls_sim_floors": {k: round(v, 4) for k, v in det_v2.cls_sim_floor.items()},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "overall": overall,
        "by_axis": axis_summary,
        "v2_failures": failures_v2,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
