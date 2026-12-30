"""Module 3b (P03b): Dormant Short-Term Memory Map for long-absence re-identification.

Upgrades Module 3 (`perception/world_state.py`) so confirmed ObjectFiles are NOT
deleted when they exceed active tracking `max_miss`. Instead, they transition to
a bounded `dormant_memory` map (default TTL = 6.0 s = 120 frames at 20 Hz):
  - Dormant entries are NOT emitted as live active predictions (zero extra ghosts).
  - Each dormant entry stores its persistent `track_id`, semantic `proto_id`,
    last seen world position, last velocity, estimated radius, leave reason
    (`occluded`, `out_of_view`, or `missing`), and timestamps.
  - When an unmatched detection arrives later, the tracker checks `dormant_memory`
    using both semantic agreement and a physically plausible spatial gate
    (comparing against both last known world position and damped velocity
    prediction) before spawning a brand-new track ID.

Compares 4 variants across 3 new 6-second scenarios + P03a's noisy/clutter test:
  1. `p03a_delete`: P03a baseline (deletes expired slots permanently).
  2. `p03b_dormant_pos_only`: dormant memory using spatial gate only (no semantic check).
  3. `p03b_dormant_sem_only`: dormant memory using prototype ID only (no spatial gate).
  4. `p03b_dormant_full`: full semantic + spatial dormant memory map.

Zero ground-truth leakage: trackers receive only per-frame 3D detections and
camera odometry `cam_x`. Ground-truth IDs and trajectories are scoring-only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass

import numpy as np

from world_state import world_state as W

DT = W.DT
LONG_FRAMES = 120  # 6.0 seconds at 20 Hz
DORMANT_TTL_FRAMES = 120  # 6.0 seconds short-term dormant memory

SCENARIOS = (
    "long_occlusion_reappear",
    "look_away_and_back",
    "true_replacement_control",
    "noisy_dropouts_and_clutter",
)

VARIANTS = (
    "p03a_delete",
    "p03b_dormant_pos_only",
    "p03b_dormant_sem_only",
    "p03b_dormant_full",
)


@dataclass
class DormantMemoryEntry:
    """Short-term episodic memory record for a temporarily unseen ObjectFile."""

    track_id: int
    proto_id: int
    proto_votes: dict[int, float]
    last_world_pos: tuple[float, float, float]
    last_vel: tuple[float, float, float]
    est_radius_m: float
    last_seen_frame: int
    dormant_since_frame: int
    leave_reason: str  # "occluded" | "out_of_view" | "missing"
    hits_before_dormant: int


def _is_out_of_camera_fov(pos_cam: tuple[float, float, float]) -> bool:
    x, y, z = pos_cam
    if z <= 0.15:
        return True
    u = W.WIDTH / 2.0 + W.FOCAL_PX * x / z
    v = W.HEIGHT / 2.0 + W.FOCAL_PX * y / z
    return u < 8.0 or u > W.WIDTH - 8.0 or v < 8.0 or v > W.HEIGHT - 8.0


class DormantMemoryWorldState:
    """Active working-memory ObjectFiles + Dormant Short-Term Memory Map."""

    def __init__(
        self,
        variant: str = "p03b_dormant_full",
        dt: float = DT,
        dormant_ttl_frames: int = DORMANT_TTL_FRAMES,
    ):
        self.variant = variant
        self.dt = dt
        self.dormant_ttl_frames = dormant_ttl_frames
        self.next_id = 1
        self.active_slots: list[W.ObjectFile] = []
        self.dormant_memory: dict[int, DormantMemoryEntry] = {}

        # Diagnostic counters (no effect on tracking logic)
        self.reactivations = 0
        self.evictions = 0

    def _spawn_new(self, det: W.Detection3D, frame_idx: int) -> W.ObjectFile:
        sl = W.ObjectFile(self.next_id, det, use_world_frame=True, frame_idx=frame_idx, dt=self.dt)
        self.next_id += 1
        if frame_idx == 0:
            sl.hits = 2
        return sl

    def _move_to_dormant(self, sl: W.ObjectFile, cam_x: float, frame_idx: int) -> None:
        # Never store unconfirmed single-frame clutter in dormant memory!
        if sl.hits < 2 or self.variant == "p03a_delete":
            return
        if sl.status == "occluded_predicted":
            reason = "occluded"
        elif _is_out_of_camera_fov(sl.cam_pos(cam_x)):
            reason = "out_of_view"
        else:
            reason = "missing"

        # Store last reliable observed world position (before long dead-reckoning drift)
        # alongside current predicted velocity.
        self.dormant_memory[sl.track_id] = DormantMemoryEntry(
            track_id=sl.track_id,
            proto_id=sl.proto_id,
            proto_votes=dict(sl.proto_votes),
            last_world_pos=sl.pos,
            last_vel=sl.vel,
            est_radius_m=sl.est_radius_m,
            last_seen_frame=sl.last_seen_frame,
            dormant_since_frame=frame_idx,
            leave_reason=reason,
            hits_before_dormant=sl.hits,
        )

    def _evict_expired_dormant(self, frame_idx: int) -> None:
        expired = [
            tid
            for tid, entry in self.dormant_memory.items()
            if (frame_idx - entry.dormant_since_frame) > self.dormant_ttl_frames
        ]
        for tid in expired:
            del self.dormant_memory[tid]
            self.evictions += 1

    def _reactivate_from_dormant(self, entry: DormantMemoryEntry, det: W.Detection3D, frame_idx: int) -> W.ObjectFile:
        """Restore a dormant ObjectFile with its exact original track_id."""
        del self.dormant_memory[entry.track_id]
        self.reactivations += 1
        sl = W.ObjectFile(entry.track_id, det, use_world_frame=True, frame_idx=frame_idx, dt=self.dt)
        # Preserve semantic history + confirmed status so reacquisition is immediate (0 frames)!
        sl.proto_votes = dict(entry.proto_votes)
        sl.proto_votes[det.proto_id] = sl.proto_votes.get(det.proto_id, 0.0) + max(0.5, det.confidence)
        sl.hits = max(2, entry.hits_before_dormant + 1)
        # Initialize velocity softly from average displacement if elapsed time is reasonable.
        dt_elapsed = max(self.dt, (frame_idx - entry.last_seen_frame) * self.dt)
        if dt_elapsed <= 4.0:
            vx = (det.pos_world[0] - entry.last_world_pos[0]) / dt_elapsed
            vy = (det.pos_world[1] - entry.last_world_pos[1]) / dt_elapsed
            vz = (det.pos_world[2] - entry.last_world_pos[2]) / dt_elapsed
            # Clamp to plausible speed so noisy jumps don't inject wild velocity.
            if math.sqrt(vx * vx + vy * vy + vz * vz) <= 0.7:
                sl.x[3:6] = [0.5 * vx, 0.5 * vy, 0.5 * vz]
        return sl

    def _match_dormant(self, unmatched_dets: list[W.Detection3D], frame_idx: int) -> tuple[list[W.ObjectFile], list[W.Detection3D]]:
        if not unmatched_dets or not self.dormant_memory or self.variant == "p03a_delete":
            return [], unmatched_dets

        entries = list(self.dormant_memory.values())
        n_e, n_d = len(entries), len(unmatched_dets)
        cost = np.full((n_e, n_d), 999.0, dtype=np.float64)

        use_sem = self.variant in ("p03b_dormant_sem_only", "p03b_dormant_full")
        use_spatial = self.variant in ("p03b_dormant_pos_only", "p03b_dormant_full")

        for ei, entry in enumerate(entries):
            dt_since_dormant = max(0.0, (frame_idx - entry.dormant_since_frame) * self.dt)
            dt_since_seen = max(self.dt, (frame_idx - entry.last_seen_frame) * self.dt)

            # Two plausible world hypotheses when an object reappears:
            # 1) It stayed near where it went dormant (stationary / look-away-and-back).
            # 2) It kept moving with damped velocity (emerging from behind a wide occluder).
            damp_t = min(dt_since_dormant, 1.8)
            pred_pos = (
                entry.last_world_pos[0] + entry.last_vel[0] * damp_t,
                entry.last_world_pos[1] + entry.last_vel[1] * damp_t,
                entry.last_world_pos[2] + entry.last_vel[2] * damp_t,
            )

            # Max physically plausible distance from either hypothesis.
            # Tighter for stationary look-away, wider for moving occluded emergence.
            speed = math.sqrt(sum(v * v for v in entry.last_vel))
            if entry.leave_reason == "out_of_view" and speed < 0.08:
                max_dist = 0.22 + 0.06 * dt_since_seen
            else:
                max_dist = min(0.75, 0.25 + 0.22 * dt_since_dormant)

            for di, det in enumerate(unmatched_dets):
                if use_sem and entry.proto_id != det.proto_id:
                    continue
                d_last = math.dist(entry.last_world_pos, det.pos_world)
                d_pred = math.dist(pred_pos, det.pos_world)
                best_d = min(d_last, d_pred)

                if use_spatial:
                    if best_d > max_dist:
                        continue
                    # Also check depth consistency (z shouldn't teleport by > 0.35 m).
                    if abs(entry.last_world_pos[2] - det.pos_world[2]) > 0.35:
                        continue
                    c = best_d / max(0.15, max_dist)
                else:
                    # `sem_only` ablation: matches any detection with same proto_id!
                    c = 0.1 + 0.01 * best_d

                cost[ei, di] = c

        pairs, _, unm_d_idx = W._assign_min_cost(cost, max_cost=1.0)
        reactivated: list[W.ObjectFile] = []
        for ei, di in pairs:
            reactivated.append(self._reactivate_from_dormant(entries[ei], unmatched_dets[di], frame_idx))
        still_unmatched = [unmatched_dets[di] for di in unm_d_idx]
        return reactivated, still_unmatched

    def step(self, detections: list[W.Detection3D], cam_x: float, frame_idx: int) -> list[dict]:
        self._evict_expired_dormant(frame_idx)

        for sl in self.active_slots:
            sl.predict()

        n_t, n_d = len(self.active_slots), len(detections)
        cost = np.full((n_t, n_d), 999.0, dtype=np.float64)
        for ti, sl in enumerate(self.active_slots):
            for di, det in enumerate(detections):
                euclid = math.dist(sl.pos, det.pos_world)
                maha = sl.mahalanobis_pos(det.pos_world)
                max_gate = 0.28 + 0.015 * sl.missed_frames
                if euclid > max_gate and maha > 6.5:
                    continue
                c = 0.65 * (euclid / 0.12) + 0.35 * min(maha, 6.0)
                if sl.proto_id != det.proto_id:
                    c += 2.2
                cost[ti, di] = c

        pairs, unm_t, unm_d = W._assign_min_cost(cost, max_cost=2.8)

        matched_slots: list[W.ObjectFile] = []
        for ti, di in pairs:
            sl = self.active_slots[ti]
            sl.update(detections[di], frame_idx)
            matched_slots.append(sl)

        surviving: list[W.ObjectFile] = list(matched_slots)
        for ti in unm_t:
            sl = self.active_slots[ti]
            sl.missed_frames += 1
            occ_id = W._predict_occluder(sl, matched_slots, cam_x)
            if occ_id is not None:
                sl.status = "occluded_predicted"
                sl.occluded_frames += 1
                sl.occluded_by_id = occ_id
                max_miss = 20
            else:
                sl.status = "missing"
                sl.occluded_by_id = None
                max_miss = 5 if sl.hits >= 2 else 1

            if sl.missed_frames <= max_miss:
                surviving.append(sl)
            else:
                # Key Module 3b upgrade: transition to dormant short-term memory!
                self._move_to_dormant(sl, cam_x, frame_idx)

        # Try reactivating dormant ObjectFiles BEFORE spawning brand-new IDs!
        unmatched_dets = [detections[di] for di in unm_d]
        reactivated, truly_new_dets = self._match_dormant(unmatched_dets, frame_idx)
        surviving.extend(reactivated)
        for det in truly_new_dets:
            surviving.append(self._spawn_new(det, frame_idx))

        self.active_slots = surviving

        # Emit ONLY confirmed active slots (dormant entries never create ghosts!).
        return [
            {
                "track_id": s.track_id,
                "proto_id": s.proto_id,
                "pos_world": s.world_pos(cam_x),
                "status": s.status,
                "occluded_by_id": s.occluded_by_id,
                "dormant_count": len(self.dormant_memory),
            }
            for s in self.active_slots
            if s.hits >= 2
        ]


# ---------------------------------------------------------------------------
# New 6-second scenarios testing long-absence & negative control
# ---------------------------------------------------------------------------

def generate_p03b_sequence(rng: random.Random, scenario: str) -> tuple[list[float], list[list[W.GTObjectFrame]], list[list[W.Detection3D]]]:
    if scenario == "noisy_dropouts_and_clutter":
        return W.generate_sequence(rng, scenario)

    cam_xs: list[float] = []
    gt_frames: list[list[W.GTObjectFrame]] = []
    det_frames: list[list[W.Detection3D]] = []
    noise_std = 0.015

    if scenario == "long_occlusion_reappear":
        # Wide near occluder hides the slowly moving far object for ~32-44 frames (1.6-2.2 s),
        # strictly longer than active max_miss=20 (1.0 s), then the far object re-emerges!
        near_z = rng.uniform(0.72, 0.82)
        far_z = rng.uniform(1.55, 1.85)
        near_y = rng.uniform(-0.03, 0.03)
        far_y = near_y * far_z / near_z + rng.uniform(-0.01, 0.01)
        near_x = rng.uniform(-0.03, 0.03)
        near_rad = 0.145  # wide obstacle
        far_rad = 0.065
        far_dir = rng.choice((-1.0, 1.0))
        far_speed = rng.uniform(0.14, 0.18)
        far_x_mid = near_x * far_z / near_z
        far_x0 = far_x_mid - far_dir * far_speed * (0.5 * LONG_FRAMES * DT)
        proto_near, proto_far = rng.sample((0, 1), k=2)

        for t in range(LONG_FRAMES):
            sec = t * DT
            cam_x = 0.0
            cam_xs.append(cam_x)
            n_w = (near_x, near_y, near_z)
            f_w = (far_x0 + far_dir * far_speed * sec, far_y, far_z)
            f_occ = W._is_fully_occluded_in_cam(f_w, far_rad, [(n_w, near_rad)])
            gt_t = [
                W.GTObjectFrame(0, proto_near, n_w, n_w, near_rad, False, True),
                W.GTObjectFrame(1, proto_far, f_w, f_w, far_rad, f_occ, True),
            ]
            gt_frames.append(gt_t)
            dets = []
            for g in gt_t:
                if g.is_fully_occluded:
                    continue
                u = W.WIDTH / 2.0 + W.FOCAL_PX * g.pos_cam[0] / g.pos_cam[2]
                if u < 4 or u > W.WIDTH - 4:
                    continue
                dw = (
                    g.pos_world[0] + rng.gauss(0.0, noise_std),
                    g.pos_world[1] + rng.gauss(0.0, noise_std),
                    max(0.3, g.pos_world[2] + rng.gauss(0.0, noise_std * 1.3)),
                )
                dets.append(W.Detection3D(g.proto_id, dw, dw, g.radius_m))
            det_frames.append(dets)
        return cam_xs, gt_frames, det_frames

    if scenario == "look_away_and_back":
        # Two stationary/slowly drifting objects sit in the workspace.
        # Camera pans completely away from frames ~25..80 (2.75 s), then pans back!
        p0, p1 = rng.sample((0, 1), k=2)
        obj0_x = rng.uniform(-0.18, -0.05)
        obj0_y = rng.uniform(-0.06, 0.06)
        obj0_z = rng.uniform(0.95, 1.25)
        obj1_x = rng.uniform(0.08, 0.22)
        obj1_y = rng.uniform(-0.06, 0.06)
        obj1_z = rng.uniform(1.30, 1.65)
        v0 = rng.uniform(-0.01, 0.01)
        v1 = rng.uniform(-0.01, 0.01)
        pan_dir = rng.choice((-1.0, 1.0))

        for t in range(LONG_FRAMES):
            sec = t * DT
            # Smooth trapezoid pan: stay at 0 (t<20), pan far away to ±1.4m (t=35..78), return to 0 (t>=95).
            if t < 20:
                cam_x = 0.0
            elif t < 35:
                cam_x = pan_dir * 1.45 * ((t - 20) / 15.0)
            elif t < 78:
                cam_x = pan_dir * 1.45
            elif t < 93:
                cam_x = pan_dir * 1.45 * (1.0 - (t - 78) / 15.0)
            else:
                cam_x = 0.0
            cam_xs.append(cam_x)

            w0 = (obj0_x + v0 * sec, obj0_y, obj0_z)
            w1 = (obj1_x + v1 * sec, obj1_y, obj1_z)
            c0 = (w0[0] - cam_x, w0[1], w0[2])
            c1 = (w1[0] - cam_x, w1[1], w1[2])

            in0 = not _is_out_of_camera_fov(c0)
            in1 = not _is_out_of_camera_fov(c1)
            gt_t = [
                W.GTObjectFrame(0, p0, w0, c0, 0.075, not in0, True),
                W.GTObjectFrame(1, p1, w1, c1, 0.075, not in1, True),
            ]
            gt_frames.append(gt_t)
            dets = []
            for g in gt_t:
                if g.is_fully_occluded:
                    continue
                dw = (
                    g.pos_world[0] + rng.gauss(0.0, noise_std),
                    g.pos_world[1] + rng.gauss(0.0, noise_std),
                    max(0.3, g.pos_world[2] + rng.gauss(0.0, noise_std * 1.3)),
                )
                dc = (dw[0] - cam_x, dw[1], dw[2])
                dets.append(W.Detection3D(g.proto_id, dc, dw, g.radius_m))
            det_frames.append(dets)
        return cam_xs, gt_frames, det_frames

    if scenario == "true_replacement_control":
        # Negative control: Object A (gt_id=0) is visible for frames 0..24, then leaves
        # permanently. At frame 55 (1.5 s later — still inside dormant TTL!), a brand-new
        # Object B (gt_id=1) enters:
        #   - Half the sequences: DIFFERENT prototype at the SAME spot (tests semantic gate!)
        #   - Half the sequences: SAME prototype at a FAR DIFFERENT spot (tests spatial gate!)
        # Correct behavior: Object B MUST get a NEW track_id (NOT steal Object A's ID!).
        same_proto = rng.random() < 0.5
        p_a = rng.choice((0, 1))
        p_b = p_a if same_proto else (1 - p_a)

        ax = rng.uniform(-0.22, -0.10)
        ay = rng.uniform(-0.05, 0.05)
        az = rng.uniform(1.00, 1.30)

        if same_proto:
            # Same appearance, but appears on the opposite side & different depth!
            bx = -ax + rng.uniform(0.28, 0.42)
            by = rng.uniform(-0.05, 0.05)
            bz = az + rng.uniform(0.45, 0.60)
        else:
            # Different appearance at nearly the exact same location!
            bx = ax + rng.uniform(-0.03, 0.03)
            by = ay + rng.uniform(-0.03, 0.03)
            bz = az + rng.uniform(-0.03, 0.03)

        for t in range(LONG_FRAMES):
            cam_xs.append(0.0)
            a_in = t < 25
            b_in = t >= 55
            gt_t = [
                W.GTObjectFrame(0, p_a, (ax, ay, az), (ax, ay, az), 0.075, False, a_in),
                W.GTObjectFrame(1, p_b, (bx, by, bz), (bx, by, bz), 0.075, False, b_in),
            ]
            gt_frames.append(gt_t)
            dets = []
            for g in gt_t:
                if not g.is_in_scene:
                    continue
                dw = (
                    g.pos_world[0] + rng.gauss(0.0, noise_std),
                    g.pos_world[1] + rng.gauss(0.0, noise_std),
                    max(0.3, g.pos_world[2] + rng.gauss(0.0, noise_std * 1.3)),
                )
                dets.append(W.Detection3D(g.proto_id, dw, dw, g.radius_m))
            det_frames.append(dets)
        return cam_xs, gt_frames, det_frames

    raise ValueError(f"Unknown scenario: {scenario}")


# ---------------------------------------------------------------------------
# Scoring (adds re-ID accuracy & false-reactivation rate)
# ---------------------------------------------------------------------------

def _score_p03b_sequence(
    scenario: str,
    gt_frames: list[list[W.GTObjectFrame]],
    pred_frames: list[list[dict]],
) -> dict:
    base = W._score_sequence(gt_frames, pred_frames)

    # Track the primary track_id assigned to each gt_id before and after long absence.
    gt_tids_by_frame: dict[int, list[tuple[int, int]]] = {}
    for t, (gt_t, preds) in enumerate(zip(gt_frames, pred_frames)):
        in_scene = [g for g in gt_t if g.is_in_scene and not g.is_fully_occluded]
        cost = np.full((len(in_scene), len(preds)), 99.0, dtype=np.float64)
        for gi, g in enumerate(in_scene):
            for pi, p in enumerate(preds):
                d = math.dist(g.pos_world, p["pos_world"])
                if d <= 0.25:
                    cost[gi, pi] = d
        pairs, _, _ = W._assign_min_cost(cost, max_cost=0.25)
        for gi, pi in pairs:
            gt_tids_by_frame.setdefault(in_scene[gi].gt_id, []).append((t, preds[pi]["track_id"]))

    # Re-ID check for long_occlusion_reappear (gt_id=1) & look_away_and_back (gt_id=0,1).
    reid_ok = 0
    reid_tot = 0
    if scenario == "long_occlusion_reappear":
        check_ids = (1,)
    elif scenario == "look_away_and_back":
        check_ids = (0, 1)
    else:
        check_ids = ()

    for gid in check_ids:
        hist = gt_tids_by_frame.get(gid, [])
        if not hist:
            continue
        early = [tid for t, tid in hist if t < 20]
        late = [tid for t, tid in hist if t >= 95]
        if early and late:
            reid_tot += 1
            if early[-1] == late[0]:
                reid_ok += 1

    # False-reactivation check for true_replacement_control:
    # Did Object B (gt_id=1) wrongly steal Object A's (gt_id=0) track_id?
    false_react = 0
    if scenario == "true_replacement_control":
        hist_a = gt_tids_by_frame.get(0, [])
        hist_b = gt_tids_by_frame.get(1, [])
        if hist_a and hist_b:
            tid_a = hist_a[-1][1]
            tid_b = hist_b[0][1]
            if tid_a == tid_b:
                false_react = 1

    base["reid_ok"] = reid_ok
    base["reid_tot"] = reid_tot
    base["false_react"] = false_react
    return base


def evaluate(seed: int, sequences: int) -> dict:
    results: dict = {}
    for scenario in SCENARIOS:
        rng = random.Random(seed)
        seq_data = [generate_p03b_sequence(rng, scenario) for _ in range(sequences)]
        scen_res: dict = {}

        for variant in VARIANTS:
            vis_tot = vis_hit = id_sw_total = ghost_total = 0
            reid_ok = reid_tot = false_react_tot = react_total = 0
            vis_errs: list[float] = []
            reacq_all: list[int] = []

            for cam_xs, gt_frames, det_frames in seq_data:
                tr = DormantMemoryWorldState(variant)
                preds = [tr.step(dets, cx, t) for t, (dets, cx) in enumerate(zip(det_frames, cam_xs))]
                sc = _score_p03b_sequence(scenario, gt_frames, preds)
                vis_tot += sc["vis_tot"]
                vis_hit += sc["vis_hit"]
                vis_errs.extend(sc["vis_errs"])
                id_sw_total += sc["id_switches"]
                ghost_total += sc["ghost_frames"]
                reacq_all.extend(sc["reacq_samples"])
                reid_ok += sc["reid_ok"]
                reid_tot += sc["reid_tot"]
                false_react_tot += sc["false_react"]
                react_total += tr.reactivations

            scen_res[variant] = {
                "visible_coverage": vis_hit / vis_tot if vis_tot else 0.0,
                "id_switches_per_seq": id_sw_total / sequences,
                "reid_accuracy": (reid_ok / reid_tot) if reid_tot else None,
                "false_reactivation_rate": (false_react_tot / sequences) if scenario == "true_replacement_control" else None,
                "mean_reacq_frames": statistics.mean(reacq_all) if reacq_all else None,
                "visible_med_err_m": statistics.median(vis_errs) if vis_errs else None,
                "ghost_frames_per_seq": ghost_total / sequences,
                "reactivations_per_seq": react_total / sequences,
            }
        results[scenario] = scen_res
    return results


# ---------------------------------------------------------------------------
# Diagnostic plot (PIL)
# ---------------------------------------------------------------------------

def save_diagnostic_figure(path: str, seed: int = 7) -> None:
    """Save 2-panel timeline comparing P03a (delete) vs P03b (dormant memory) on
    `long_occlusion_reappear` and `look_away_and_back` — showing track ID continuity!
    """
    from PIL import Image, ImageDraw

    W_PAN, H_PAN = 520, 250
    pad = 44
    out = Image.new("RGB", (W_PAN * 2 + 20, H_PAN + 68), (14, 16, 22))
    od = ImageDraw.Draw(out)

    for p_idx, (scenario, title) in enumerate(
        [
            ("long_occlusion_reappear", "1. Long Occlusion (~2s): P03a Delete vs P03b Dormant"),
            ("look_away_and_back", "2. Look Away (~3s) & Back: P03a Delete vs P03b Dormant"),
        ]
    ):
        rng = random.Random(seed)
        cam_xs, gt_frames, det_frames = generate_p03b_sequence(rng, scenario)
        tr_a = DormantMemoryWorldState("p03a_delete")
        tr_b = DormantMemoryWorldState("p03b_dormant_full")
        preds_a = [tr_a.step(d, cx, t) for t, (d, cx) in enumerate(zip(det_frames, cam_xs))]
        preds_b = [tr_b.step(d, cx, t) for t, (d, cx) in enumerate(zip(det_frames, cam_xs))]

        ox = p_idx * (W_PAN + 20)
        od.text((ox + 14, 10), title, fill=(235, 240, 248))

        def _px(t: float, x_m: float) -> tuple[float, float]:
            sx = ox + pad + (t / (LONG_FRAMES - 1)) * (W_PAN - 2 * pad)
            sy = 40 + (0.60 - x_m) / 1.20 * (H_PAN - 36)
            return sx, sy

        # Shade absence band for GT object 1
        abs_ts = [t for t, gts in enumerate(gt_frames) if gts[1].is_fully_occluded]
        if abs_ts:
            x0, _ = _px(min(abs_ts), 0.0)
            x1, _ = _px(max(abs_ts), 0.0)
            od.rectangle((x0, 40, x1, 40 + H_PAN - 36), fill=(46, 30, 42))
            od.text((x0 + 4, 44), f"UNSEEN ({len(abs_ts)} fr)", fill=(235, 150, 175))

        od.rectangle((ox + pad, 40, ox + W_PAN - pad, 40 + H_PAN - 36), outline=(70, 78, 92), width=1)
        od.text((ox + 4, 40), "+0.6m", fill=(160, 170, 185))
        od.text((ox + 4, 40 + H_PAN - 48), "-0.6m", fill=(160, 170, 185))
        od.text((ox + pad, H_PAN + 12), "t=0s", fill=(160, 170, 185))
        od.text((ox + W_PAN - pad - 28, H_PAN + 12), "t=6.0s", fill=(160, 170, 185))

        # Ground-truth curves (white)
        for gid in (0, 1):
            pts = [_px(t, gts[gid].pos_world[0]) for t, gts in enumerate(gt_frames)]
            od.line(pts, fill=(210, 215, 225), width=2)

        # Color by track_id: original IDs (1=green, 2=cyan); NEW broken IDs (>=3)=red!
        def _tid_col(tid: int) -> tuple[int, int, int]:
            if tid == 1:
                return (80, 230, 140)
            if tid == 2:
                return (70, 225, 255)
            return (255, 85, 85)

        # Draw P03a slightly above (+4 px) as hollow rings; P03b as solid dots right on curve.
        for t, preds in enumerate(preds_a):
            for p in preds:
                if p["status"] != "visible":
                    continue
                px, py = _px(t, p["pos_world"][0])
                col = _tid_col(p["track_id"])
                od.ellipse((px - 3, py - 9, px + 3, py - 3), outline=col, width=1)

        for t, preds in enumerate(preds_b):
            for p in preds:
                px, py = _px(t, p["pos_world"][0])
                col = (255, 110, 220) if p["status"] == "occluded_predicted" else _tid_col(p["track_id"])
                od.ellipse((px - 2, py - 2, px + 2, py + 2), fill=col)

        od.text((ox + pad, H_PAN + 30), "Solid=P03b Dormant  Ring(above)=P03a Delete", fill=(200, 210, 225))
        od.text((ox + pad, H_PAN + 46), "Green/Cyan=Original ID kept   Red=NEW ID (amnesia!)", fill=(235, 145, 145))

    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sequences", type=int, default=60, help="Sequences per scenario")
    parser.add_argument("--save-figure", type=str, default=None)
    args = parser.parse_args()

    payload = {
        "seed": args.seed,
        "sequences_per_scenario": args.sequences,
        "long_frames": LONG_FRAMES,
        "dormant_ttl_frames": DORMANT_TTL_FRAMES,
        "dt_s": DT,
        "results": evaluate(args.seed, args.sequences),
    }
    if args.save_figure:
        save_diagnostic_figure(args.save_figure, args.seed)
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
