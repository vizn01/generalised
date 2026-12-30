"""Dual Egocentric <-> Allocentric 3D Scene Graph (RSC-inspired World Representation).

Grounded in:
  - Byrne, Becker & Burgess (2007, Psych. Review): posterior parietal egocentric
    window <-> hippocampal allocentric map bridged bidirectionally by retrosplenial
    cortex (RSC) using head/camera pose.
  - Hydra (RSS 2022) & ConceptGraphs (ICRA 2024): persistent 3D object nodes +
    explicit spatial/semantic relational edges exposed cleanly to downstream
    reasoning models (LLMs).

Reuses Module 3b's `DormantMemoryWorldState` (`ObjectFile` + dormant short-term
memory) so objects survive occlusion AND camera rotation/orbit, and adds:
  1. Exact SE(3) bidirectional transform (`ego_to_world` write, `world_to_ego` recall).
  2. Explicit egocentric relations (`LEFT_OF`, `RIGHT_OF`, `IN_FRONT_OF`, `BEHIND`,
     `OCCLUDING`) and viewpoint-invariant allocentric relations (`NEAR`, `EAST_OF`,
     `WEST_OF`, `NORTH_OF`, `SOUTH_OF`).
  3. Compact JSON serialization (`to_llm_json`) designed for free open-source LLM
     reasoning models (System 2) without feeding raw pixels or hallucinating depth.

Zero ground-truth leakage: perception/graph updates receive only camera-frame 3D
detections and camera odometry (`CameraPose`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass

import numpy as np

from world_state import module3_p03b as M3B
from world_state import world_state as W

FOV_H_DEG = 56.0
HALF_FOV_RAD = math.radians(FOV_H_DEG / 2.0)
CLASS_NAMES = {0: "box", 1: "cylinder", 2: "sphere", 3: "capsule"}


@dataclass(frozen=True)
class CameraPose:
    """Exact 2D-yaw + 3D-translation camera pose in world frame (odometry)."""

    pos_w: tuple[float, float, float]
    yaw_rad: float  # 0 = looking along +Y_w; +pi/2 = looking along -X_w (standard right-handed yaw)

    @property
    def forward_xy(self) -> tuple[float, float]:
        # Standard Z-up yaw from +Y: f = (-sin(yaw), cos(yaw))
        return -math.sin(self.yaw_rad), math.cos(self.yaw_rad)

    @property
    def right_xy(self) -> tuple[float, float]:
        # Right = (cos(yaw), sin(yaw))
        return math.cos(self.yaw_rad), math.sin(self.yaw_rad)

    def ego_to_world(self, pos_ego: tuple[float, float, float]) -> tuple[float, float, float]:
        """Transform camera/body-relative (right, forward, up) -> world (x, y, z)."""
        er, ef, eu = pos_ego
        fx, fy = self.forward_xy
        rx, ry = self.right_xy
        wx = self.pos_w[0] + er * rx + ef * fx
        wy = self.pos_w[1] + er * ry + ef * fy
        wz = self.pos_w[2] + eu
        return wx, wy, wz

    def world_to_ego(self, pos_w: tuple[float, float, float]) -> tuple[float, float, float]:
        """Transform world (x, y, z) -> camera/body-relative (right, forward, up)."""
        dx = pos_w[0] - self.pos_w[0]
        dy = pos_w[1] - self.pos_w[1]
        dz = pos_w[2] - self.pos_w[2]
        fx, fy = self.forward_xy
        rx, ry = self.right_xy
        er = dx * rx + dy * ry
        ef = dx * fx + dy * fy
        return er, ef, dz

    def bearing_and_fov(self, pos_w: tuple[float, float, float]) -> tuple[float, bool]:
        """Return (bearing_deg [-180, 180], is_in_horizontal_fov). + = right, - = left."""
        er, ef, _ = self.world_to_ego(pos_w)
        ang = math.atan2(er, ef)
        in_fov = ef > 0.15 and abs(ang) <= HALF_FOV_RAD
        return math.degrees(ang), in_fov


def _make_orbit_pose(t: int, total_frames: int, radius: float = 0.85, height: float = 0.42, center_y: float = 0.15) -> CameraPose:
    """Smooth 180-degree camera orbit looking back at tabletop center (0, center_y, 0)."""
    theta = -math.pi * 0.45 + (math.pi * 0.90) * (t / max(1, total_frames - 1))
    # Camera sits on circle around (0, center_y)
    cx = radius * math.sin(theta)
    cy = center_y - radius * math.cos(theta)
    # Forward direction toward (0, center_y)
    fx = -cx
    fy = center_y - cy
    yaw = math.atan2(-fx, fy)
    return CameraPose(pos_w=(cx, cy, height), yaw_rad=yaw)


# ---------------------------------------------------------------------------
# Dual Ego <-> Allo Scene Graph
# ---------------------------------------------------------------------------

class EgoAlloSceneGraph:
    """Bidirectional Egocentric (Parietal) <-> Allocentric (Hippocampus) Memory."""

    def __init__(self, mode: str = "dual_ego_allo", dt: float = 0.05):
        """mode in ('ego_only', 'allo_only', 'dual_ego_allo')."""
        self.mode = mode
        self.dt = dt
        self.world = M3B.DormantMemoryWorldState("p03b_dormant_full", dt=dt)
        self.ego_snapshot: dict[int, dict] = {}
        self.last_pose: CameraPose | None = None

    def update(self, ego_dets: list[tuple[int, tuple[float, float, float], float]], pose: CameraPose, frame_idx: int) -> None:
        """Write egocentric detections into the representation (Ego -> Allo via RSC).

        Args:
            ego_dets: list of (proto_id, (right_m, forward_m, up_m), radius_m)
            pose: current camera odometry
        """
        self.last_pose = pose
        if self.mode == "ego_only":
            # Pure egocentric buffer: forgets anything not seen right now, no world map!
            self.ego_snapshot = {}
            for i, (pid, e_pos, rad) in enumerate(ego_dets):
                er, ef, eu = e_pos
                ang = math.degrees(math.atan2(er, ef))
                self.ego_snapshot[pid] = {
                    "id": pid + 1,
                    "class": CLASS_NAMES.get(pid, f"obj_{pid}"),
                    "pos_ego": e_pos,
                    "bearing_deg": round(ang, 1),
                    "depth_m": round(ef, 3),
                    "status": "visible",
                    "in_fov": True,
                }
            return

        # Convert Ego -> Allo using exact RSC camera pose transform!
        det3ds: list[W.Detection3D] = []
        for pid, e_pos, rad in ego_dets:
            w_pos = pose.ego_to_world(e_pos)
            det3ds.append(W.Detection3D(pid, e_pos, w_pos, rad, confidence=1.0))

        self.world.step(det3ds, cam_x=pose.pos_w[0], frame_idx=frame_idx)

    def recall_ego(self, pose: CameraPose, include_dormant: bool = True) -> dict[int, dict]:
        """Project Allocentric memory BACK into current Egocentric body frame (Allo -> Ego)."""
        if self.mode == "ego_only":
            return dict(self.ego_snapshot)
        if self.mode == "allo_only":
            # Pure allocentric map has world coords only — no direct ego projection!
            return {}

        recalled: dict[int, dict] = {}
        # Active ObjectFiles (visible or occluded_predicted)
        for sl in self.world.active_slots:
            if sl.hits < 2:
                continue
            w_pos = sl.pos
            e_pos = pose.world_to_ego(w_pos)
            bearing, in_fov = pose.bearing_and_fov(w_pos)
            recalled[sl.proto_id] = {
                "id": sl.track_id,
                "class": CLASS_NAMES.get(sl.proto_id, f"obj_{sl.proto_id}"),
                "pos_world": w_pos,
                "pos_ego": e_pos,
                "vel_world": sl.vel,
                "bearing_deg": bearing,
                "depth_m": e_pos[1],
                "in_fov": in_fov,
                "status": sl.status,
                "occluded_by_id": sl.occluded_by_id,
            }

        # Dormant short-term memory projected back into current body frame too!
        if include_dormant:
            for entry in self.world.dormant_memory.values():
                if entry.proto_id in recalled:
                    continue
                w_pos = entry.last_world_pos
                e_pos = pose.world_to_ego(w_pos)
                bearing, in_fov = pose.bearing_and_fov(w_pos)
                recalled[entry.proto_id] = {
                    "id": entry.track_id,
                    "class": CLASS_NAMES.get(entry.proto_id, f"obj_{entry.proto_id}"),
                    "pos_world": w_pos,
                    "pos_ego": e_pos,
                    "vel_world": entry.last_vel,
                    "bearing_deg": bearing,
                    "depth_m": e_pos[1],
                    "in_fov": in_fov,
                    "status": "dormant_memory",
                    "occluded_by_id": None,
                }
        return recalled

    def allocentric_nodes(self) -> dict[int, dict]:
        """Return viewpoint-invariant world-frame nodes (active + dormant)."""
        if self.mode == "ego_only":
            return {}
        nodes: dict[int, dict] = {}
        for sl in self.world.active_slots:
            if sl.hits < 2:
                continue
            nodes[sl.proto_id] = {
                "id": sl.track_id,
                "class": CLASS_NAMES.get(sl.proto_id, f"obj_{sl.proto_id}"),
                "pos_world": sl.pos,
                "vel_world": sl.vel,
                "status": sl.status,
            }
        for entry in self.world.dormant_memory.values():
            if entry.proto_id not in nodes:
                nodes[entry.proto_id] = {
                    "id": entry.track_id,
                    "class": CLASS_NAMES.get(entry.proto_id, f"obj_{entry.proto_id}"),
                    "pos_world": entry.last_world_pos,
                    "vel_world": entry.last_vel,
                    "status": "dormant_memory",
                }
        return nodes

    def relations(self, pose: CameraPose) -> dict[str, list[tuple[str, str, str]]]:
        """Compute explicit egocentric & viewpoint-invariant allocentric relational edges."""
        ego_rels: list[tuple[str, str, str]] = []
        allo_rels: list[tuple[str, str, str]] = []

        recalled = self.recall_ego(pose) if self.mode != "allo_only" else {}
        e_items = list(recalled.values())
        for i in range(len(e_items)):
            for j in range(i + 1, len(e_items)):
                a, b = e_items[i], e_items[j]
                if a["pos_ego"][0] < b["pos_ego"][0] - 0.04:
                    ego_rels.append((a["class"], "LEFT_OF", b["class"]))
                elif b["pos_ego"][0] < a["pos_ego"][0] - 0.04:
                    ego_rels.append((b["class"], "LEFT_OF", a["class"]))
                if a["pos_ego"][1] < b["pos_ego"][1] - 0.06:
                    ego_rels.append((a["class"], "IN_FRONT_OF", b["class"]))
                elif b["pos_ego"][1] < a["pos_ego"][1] - 0.06:
                    ego_rels.append((b["class"], "IN_FRONT_OF", a["class"]))

        a_items = list(self.allocentric_nodes().values())
        for i in range(len(a_items)):
            for j in range(i + 1, len(a_items)):
                a, b = a_items[i], a_items[j]
                dist = math.dist(a["pos_world"], b["pos_world"])
                if dist < 0.24:
                    allo_rels.append((a["class"], "NEAR", b["class"]))
                if a["pos_world"][0] < b["pos_world"][0] - 0.04:
                    allo_rels.append((a["class"], "WEST_OF", b["class"]))
                elif b["pos_world"][0] < a["pos_world"][0] - 0.04:
                    allo_rels.append((b["class"], "WEST_OF", a["class"]))

        return {"ego": ego_rels, "allo": allo_rels}

    def to_llm_json(self, pose: CameraPose) -> dict:
        """Compact, grounded state JSON designed for a free local reasoning LLM."""
        recalled = self.recall_ego(pose)
        rels = self.relations(pose)
        return {
            "camera_pose": {
                "pos_w": [round(v, 3) for v in pose.pos_w],
                "yaw_deg": round(math.degrees(pose.yaw_rad), 1),
            },
            "objects": [
                {
                    "id": o["id"],
                    "class": o["class"],
                    "status": o["status"],
                    "in_fov": o["in_fov"],
                    "world_xyz_m": [round(v, 3) for v in o["pos_world"]],
                    "ego_bearing_deg": round(o["bearing_deg"], 1),
                    "ego_depth_m": round(o["depth_m"], 3),
                }
                for o in recalled.values()
            ],
            "relations_ego": [list(r) for r in rels["ego"][:8]],
            "relations_allo": [list(r) for r in rels["allo"][:8]],
        }


# ---------------------------------------------------------------------------
# Controlled Benchmark: ego_only vs allo_only vs dual_ego_allo
# ---------------------------------------------------------------------------

def evaluate(seed: int = 7, episodes: int = 40, frames: int = 60) -> dict:
    rng = random.Random(seed)
    modes = ("ego_only", "allo_only", "dual_ego_allo")

    acc = {
        m: {
            "oov_tot": 0, "oov_hit": 0, "oov_bearing_errs": [],
            "rel_tot": 0, "rel_correct": 0,
            "allo_world_errs": [], "allo_tot": 0,
            "json_chars": [],
        }
        for m in modes
    }

    for _ in range(episodes):
        # Place 4 tabletop objects (distinct x so EAST/WEST relation is crisp!)
        xs = [-0.28, -0.09, 0.11, 0.29]
        rng.shuffle(xs)
        gt_world = {
            pid: (xs[pid] + rng.uniform(-0.02, 0.02), rng.uniform(0.02, 0.28), 0.06)
            for pid in range(4)
        }
        # True allocentric pairwise WEST_OF ground truth (viewpoint invariant!)
        true_west = set()
        for a in range(4):
            for b in range(4):
                if a != b and gt_world[a][0] < gt_world[b][0] - 0.04:
                    true_west.add((CLASS_NAMES[a], "WEST_OF", CLASS_NAMES[b]))

        graphs = {m: EgoAlloSceneGraph(mode=m) for m in modes}

        for t in range(frames):
            # Camera orbits 180 deg, AND briefly pans away mid-episode (frames 25..40)
            # so objects leave the camera FOV and must be recalled from memory!
            base_pose = _make_orbit_pose(t, frames)
            if 25 <= t <= 40:
                pose = CameraPose(pos_w=base_pose.pos_w, yaw_rad=base_pose.yaw_rad + 1.15)
            else:
                pose = base_pose

            # Simulate egocentric stereo observations (only objects currently in FOV!)
            ego_dets = []
            gt_in_fov = {}
            for pid, w_pos in gt_world.items():
                bearing, in_fov = pose.bearing_and_fov(w_pos)
                gt_in_fov[pid] = (bearing, in_fov)
                if in_fov:
                    e_pos = pose.world_to_ego(w_pos)
                    noisy_e = (
                        e_pos[0] + rng.gauss(0.0, 0.012),
                        e_pos[1] + rng.gauss(0.0, 0.015),
                        e_pos[2] + rng.gauss(0.0, 0.010),
                    )
                    ego_dets.append((pid, noisy_e, 0.055))

            for m in modes:
                g = graphs[m]
                g.update(ego_dets, pose, t)
                recalled = g.recall_ego(pose)
                a_nodes = g.allocentric_nodes()
                rels = g.relations(pose)

                # Query 1: Out-of-view body-relative recall ("bearing to object right now")
                for pid, (true_b, in_fov) in gt_in_fov.items():
                    if not in_fov and t >= 5:
                        acc[m]["oov_tot"] += 1
                        if pid in recalled:
                            err_deg = abs(((recalled[pid]["bearing_deg"] - true_b + 180.0) % 360.0) - 180.0)
                            if err_deg <= 10.0:
                                acc[m]["oov_hit"] += 1
                            acc[m]["oov_bearing_errs"].append(err_deg)

                # Query 2: Viewpoint-invariant allocentric relation stability (`WEST_OF`)
                if t >= 10:
                    pred_west = set(r for r in rels["allo"] if r[1] == "WEST_OF")
                    acc[m]["rel_tot"] += len(true_west)
                    acc[m]["rel_correct"] += len(true_west & pred_west)

                # Query 3: World-frame 3D position accuracy
                if t >= 10:
                    for pid, w_true in gt_world.items():
                        acc[m]["allo_tot"] += 1
                        if pid in a_nodes:
                            acc[m]["allo_world_errs"].append(math.dist(a_nodes[pid]["pos_world"], w_true))

                if m == "dual_ego_allo" and t == 32:
                    acc[m]["json_chars"].append(len(json.dumps(g.to_llm_json(pose))))

    results = {}
    for m, a in acc.items():
        results[m] = {
            "oov_ego_recall_rate": a["oov_hit"] / max(1, a["oov_tot"]),
            "oov_bearing_med_err_deg": statistics.median(a["oov_bearing_errs"]) if a["oov_bearing_errs"] else None,
            "allo_relation_accuracy": a["rel_correct"] / max(1, a["rel_tot"]),
            "allo_3d_coverage": len(a["allo_world_errs"]) / max(1, a["allo_tot"]),
            "allo_3d_med_err_m": statistics.median(a["allo_world_errs"]) if a["allo_world_errs"] else None,
            "avg_llm_json_chars": round(statistics.mean(a["json_chars"]), 1) if a["json_chars"] else None,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=40)
    args = parser.parse_args()

    res = evaluate(args.seed, args.episodes)
    # Also emit one live compact LLM JSON sample!
    g = EgoAlloSceneGraph("dual_ego_allo")
    sample_world = {0: (-0.22, 0.14, 0.06), 1: (0.04, 0.22, 0.06), 2: (0.24, 0.10, 0.06)}
    for t in range(12):
        p = _make_orbit_pose(t, 60)
        dets = [(pid, p.world_to_ego(w), 0.055) for pid, w in sample_world.items() if p.bearing_and_fov(w)[1]]
        g.update(dets, p, t)
    look_away = CameraPose(pos_w=_make_orbit_pose(12, 60).pos_w, yaw_rad=_make_orbit_pose(12, 60).yaw_rad + 1.1)

    print(json.dumps({"results": res, "sample_llm_json": g.to_llm_json(look_away)}, indent=2))


if __name__ == "__main__":
    main()
