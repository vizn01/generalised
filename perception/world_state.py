"""Module 3 (P03a): Persistent Object-File World State across occlusion & camera motion.

Tests the neuroscience-inspired "object file" principle (Kahneman, Treisman &
Gibbs, 1992): maintaining persistent spatiotemporal object slots over time so
identity and estimated 3D state survive full occlusion, identical appearances,
camera translation, sensor jitter, and transient detection dropouts.

Zero ground-truth leakage: trackers receive only per-frame 3D detections
(matching the Module 1 + Module 2 contract) and camera odometry `cam_x`. Ground-
truth trajectories, object IDs, and true occlusion flags are used strictly for
scoring.

Also includes `--e2e-demo` to run Modules 1 + 2 + 3 together from rendered raw
stereo RGB frames across a moving occlusion sequence.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from dataclasses import dataclass

import numpy as np

from perception import hierarchy as H

WIDTH, HEIGHT, FOCAL_PX = H.WIDTH, H.HEIGHT, H.FOCAL_PX
DT = 0.05  # 20 Hz frame rate
NUM_FRAMES = 40

SCENARIOS = (
    "full_occlusion_pass",
    "identical_twins_cross",
    "camera_pan_occlusion",
    "noisy_dropouts_and_clutter",
)

VARIANTS = (
    "framewise_only",
    "appearance_only",
    "motion_only_kf",
    "world_no_ego",
    "world_state_persistent",
)


@dataclass(frozen=True)
class Detection3D:
    """Output contract handed from Modules 1 + 2 to Module 3."""

    proto_id: int
    pos_cam: tuple[float, float, float]
    pos_world: tuple[float, float, float]
    est_radius_m: float
    confidence: float = 1.0
    is_occluded: bool = False


@dataclass(frozen=True)
class GTObjectFrame:
    """Scoring-only ground-truth state of one object at frame t."""

    gt_id: int
    proto_id: int
    pos_world: tuple[float, float, float]
    pos_cam: tuple[float, float, float]
    radius_m: float
    is_fully_occluded: bool
    is_in_scene: bool


# ---------------------------------------------------------------------------
# Constant-velocity 3D Kalman Filter (per ObjectFile slot)
# ---------------------------------------------------------------------------

def _kf_make_matrices(dt: float, q_pos: float = 1e-4, q_vel: float = 2e-3, r_meas: float = 4e-4):
    F = np.eye(6, dtype=np.float64)
    F[0, 3] = dt
    F[1, 4] = dt
    F[2, 5] = dt
    H_mat = np.zeros((3, 6), dtype=np.float64)
    H_mat[0, 0] = 1.0
    H_mat[1, 1] = 1.0
    H_mat[2, 2] = 1.0
    Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel]).astype(np.float64)
    R = np.diag([r_meas, r_meas, r_meas]).astype(np.float64)
    return F, H_mat, Q, R


class ObjectFile:
    """Persistent episodic representation of one physical object."""

    def __init__(self, track_id: int, det: Detection3D, use_world_frame: bool, frame_idx: int, dt: float = DT):
        self.track_id = track_id
        self.use_world_frame = use_world_frame
        pos = det.pos_world if use_world_frame else det.pos_cam
        self.x = np.array([pos[0], pos[1], pos[2], 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.002, 0.002, 0.003, 0.4, 0.4, 0.4]).astype(np.float64)
        self.F, self.H_mat, self.Q, self.R = _kf_make_matrices(dt)

        # Semantic binding (updated with EMA / majority vote on matched detections).
        self.proto_votes: dict[int, float] = {det.proto_id: max(0.5, det.confidence)}
        self.est_radius_m = det.est_radius_m

        # Lifecycle & permanence state.
        self.status = "visible"  # "visible" | "occluded_predicted" | "missing"
        self.hits = 1
        self.age = 1
        self.missed_frames = 0
        self.occluded_frames = 0
        self.occluded_by_id: int | None = None
        self.last_seen_frame = frame_idx

    @property
    def proto_id(self) -> int:
        return max(self.proto_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def pos(self) -> tuple[float, float, float]:
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    @property
    def vel(self) -> tuple[float, float, float]:
        return float(self.x[3]), float(self.x[4]), float(self.x[5])

    @property
    def is_confirmed(self) -> bool:
        return self.hits >= 2 or self.age == 1

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1

    def update(self, det: Detection3D, frame_idx: int) -> None:
        meas = np.array(det.pos_world if self.use_world_frame else det.pos_cam, dtype=np.float64)
        S = self.H_mat @ self.P @ self.H_mat.T + self.R
        K = self.P @ self.H_mat.T @ np.linalg.inv(S)
        innov = meas - self.H_mat @ self.x
        self.x = self.x + K @ innov
        I = np.eye(6, dtype=np.float64)
        self.P = (I - K @ self.H_mat) @ self.P

        self.proto_votes[det.proto_id] = self.proto_votes.get(det.proto_id, 0.0) + max(0.5, det.confidence)
        self.est_radius_m = 0.7 * self.est_radius_m + 0.3 * det.est_radius_m
        self.hits += 1
        self.missed_frames = 0
        self.occluded_frames = 0
        self.occluded_by_id = None
        self.status = "visible"
        self.last_seen_frame = frame_idx

    def world_pos(self, cam_x: float) -> tuple[float, float, float]:
        if self.use_world_frame:
            return self.pos
        # If tracker operates in camera frame, convert back to world ONLY for scoring.
        return self.pos[0] + cam_x, self.pos[1], self.pos[2]

    def cam_pos(self, cam_x: float) -> tuple[float, float, float]:
        if self.use_world_frame:
            return self.pos[0] - cam_x, self.pos[1], self.pos[2]
        return self.pos

    def mahalanobis_pos(self, meas_xyz: tuple[float, float, float]) -> float:
        innov = np.array(meas_xyz, dtype=np.float64) - self.x[:3]
        S = self.P[:3, :3] + self.R
        return float(math.sqrt(max(0.0, float(innov.T @ np.linalg.inv(S) @ innov))))


# ---------------------------------------------------------------------------
# Optimal small-N bipartite assignment (zero scipy dependency)
# ---------------------------------------------------------------------------

def _assign_min_cost(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Exact optimal assignment for small track/det counts (greedy fallback if >7)."""
    n_t, n_d = cost.shape
    if n_t == 0 or n_d == 0:
        return [], list(range(n_t)), list(range(n_d))

    if max(n_t, n_d) <= 7:
        # Exact search over valid partial matchings.
        best_score = float("inf")
        best_pairs: list[tuple[int, int]] = []
        BIG = max_cost + 1.0

        if n_t <= n_d:
            for perm in itertools.permutations(range(n_d), n_t):
                pairs = []
                total = 0.0
                for ti, di in enumerate(perm):
                    c = float(cost[ti, di])
                    if c <= max_cost:
                        pairs.append((ti, di))
                        total += c
                    else:
                        total += BIG
                if total < best_score:
                    best_score = total
                    best_pairs = pairs
        else:
            for perm in itertools.permutations(range(n_t), n_d):
                pairs = []
                total = 0.0
                for di, ti in enumerate(perm):
                    c = float(cost[ti, di])
                    if c <= max_cost:
                        pairs.append((ti, di))
                        total += c
                    else:
                        total += BIG
                if total < best_score:
                    best_score = total
                    best_pairs = pairs
        matched_t = {ti for ti, _ in best_pairs}
        matched_d = {di for _, di in best_pairs}
        return best_pairs, [i for i in range(n_t) if i not in matched_t], [j for j in range(n_d) if j not in matched_d]

    # Greedy fallback for larger scenes.
    pairs = []
    used_t: set[int] = set()
    used_d: set[int] = set()
    flat = sorted((float(cost[i, j]), i, j) for i in range(n_t) for j in range(n_d) if cost[i, j] <= max_cost)
    for _, i, j in flat:
        if i not in used_t and j not in used_d:
            pairs.append((i, j))
            used_t.add(i)
            used_d.add(j)
    return pairs, [i for i in range(n_t) if i not in used_t], [j for j in range(n_d) if j not in used_d]


# ---------------------------------------------------------------------------
# Causal occlusion ray check (pure predicted 3D geometry — no GT!)
# ---------------------------------------------------------------------------

def _predict_occluder(slot: ObjectFile, visible_slots: list[ObjectFile], cam_x: float) -> int | None:
    """Return track_id of a visible closer object whose viewing ray covers `slot`."""
    tx, ty, tz = slot.cam_pos(cam_x)
    if tz <= 0.1:
        return None
    tu = WIDTH / 2.0 + FOCAL_PX * tx / tz
    tv = HEIGHT / 2.0 + FOCAL_PX * ty / tz
    for other in visible_slots:
        if other.track_id == slot.track_id:
            continue
        ox, oy, oz = other.cam_pos(cam_x)
        if oz <= 0.1 or oz >= tz - 0.05:
            continue
        ou = WIDTH / 2.0 + FOCAL_PX * ox / oz
        ov = HEIGHT / 2.0 + FOCAL_PX * oy / oz
        o_rad_px = FOCAL_PX * other.est_radius_m / oz
        # Generous +4 px margin covers prediction uncertainty & partial grazing.
        if abs(tu - ou) <= o_rad_px + 4.0 and abs(tv - ov) <= o_rad_px + 4.0:
            return other.track_id
    return None


# ---------------------------------------------------------------------------
# Tracker variants
# ---------------------------------------------------------------------------

class WorldStateTracker:
    """Configurable tracker implementing all 5 comparison variants cleanly."""

    def __init__(self, variant: str, dt: float = DT):
        self.variant = variant
        self.dt = dt
        self.next_id = 1
        self.slots: list[ObjectFile] = []

    def _spawn(self, det: Detection3D, use_world: bool, frame_idx: int) -> ObjectFile:
        slot = ObjectFile(self.next_id, det, use_world_frame=use_world, frame_idx=frame_idx, dt=self.dt)
        self.next_id += 1
        return slot

    def step(self, detections: list[Detection3D], cam_x: float, frame_idx: int) -> list[dict]:
        """Advance state by one frame and return active object predictions in world frame."""
        # Variant 1: memoryless framewise baseline.
        if self.variant == "framewise_only":
            self.slots = []
            out = []
            for det in detections:
                tid = self.next_id
                self.next_id += 1
                out.append(
                    {
                        "track_id": tid,
                        "proto_id": det.proto_id,
                        "pos_world": det.pos_world,
                        "status": "visible",
                    }
                )
            return out

        # Variant 2: appearance-only matching (no motion prediction, no occlusion memory).
        if self.variant == "appearance_only":
            n_t, n_d = len(self.slots), len(detections)
            cost = np.full((n_t, n_d), 99.0, dtype=np.float64)
            for ti, sl in enumerate(self.slots):
                for di, det in enumerate(detections):
                    # Pure prototype match (distance only breaks ties when same proto repeats? No — strictly proto!).
                    cost[ti, di] = 0.0 if sl.proto_id == det.proto_id else 50.0
            pairs, unm_t, unm_d = _assign_min_cost(cost, max_cost=1.0)
            new_slots = []
            for ti, di in pairs:
                sl = self.slots[ti]
                det = detections[di]
                sl.x[:3] = det.pos_world
                sl.hits += 1
                sl.missed_frames = 0
                sl.status = "visible"
                new_slots.append(sl)
            # Appearance-only has no permanence prediction -> drops unmatched slots immediately.
            for di in unm_d:
                new_slots.append(self._spawn(detections[di], use_world=True, frame_idx=frame_idx))
            self.slots = new_slots
            return [
                {"track_id": s.track_id, "proto_id": s.proto_id, "pos_world": s.world_pos(cam_x), "status": s.status}
                for s in self.slots
            ]

        # Variants 3, 4, 5: Kalman ObjectFile trackers.
        use_world = self.variant != "world_no_ego"
        use_semantic = self.variant in ("world_no_ego", "world_state_persistent")
        use_occ_reason = self.variant in ("world_no_ego", "world_state_persistent")
        require_confirm = self.variant in ("world_no_ego", "world_state_persistent")

        for sl in self.slots:
            sl.predict()

        n_t, n_d = len(self.slots), len(detections)
        cost = np.full((n_t, n_d), 999.0, dtype=np.float64)
        for ti, sl in enumerate(self.slots):
            for di, det in enumerate(detections):
                meas = det.pos_world if use_world else det.pos_cam
                euclid = math.dist(sl.pos, meas)
                maha = sl.mahalanobis_pos(meas)
                # Gate impossible teleports while allowing reasonable recovery after occlusion.
                max_gate = 0.28 + 0.015 * sl.missed_frames
                if euclid > max_gate and maha > 6.5:
                    continue
                c = 0.65 * (euclid / 0.12) + 0.35 * min(maha, 6.0)
                if use_semantic and sl.proto_id != det.proto_id:
                    c += 2.2  # Strong semantic cue, yet still overridable if motion is unambiguous.
                cost[ti, di] = c

        pairs, unm_t, unm_d = _assign_min_cost(cost, max_cost=2.8)

        matched_slots: list[ObjectFile] = []
        for ti, di in pairs:
            sl = self.slots[ti]
            sl.update(detections[di], frame_idx)
            matched_slots.append(sl)

        surviving: list[ObjectFile] = list(matched_slots)
        for ti in unm_t:
            sl = self.slots[ti]
            sl.missed_frames += 1
            if use_occ_reason:
                occ_id = _predict_occluder(sl, matched_slots, cam_x)
                if occ_id is not None:
                    sl.status = "occluded_predicted"
                    sl.occluded_frames += 1
                    sl.occluded_by_id = occ_id
                    max_miss = 20  # Keep occluded object file alive much longer!
                else:
                    sl.status = "missing"
                    sl.occluded_by_id = None
                    # Retire unconfirmed clutter quickly (2 frames); clear-view departures after 5.
                    max_miss = 5 if sl.hits >= 2 else 1
            else:
                sl.status = "occluded_predicted"
                sl.occluded_frames += 1
                max_miss = 12 if sl.hits >= 2 else 2

            if sl.missed_frames <= max_miss:
                surviving.append(sl)

        for di in unm_d:
            sl = self._spawn(detections[di], use_world=use_world, frame_idx=frame_idx)
            # In clean initial frame 0, confirm immediately; after frame 0 require 2 hits to reject clutter!
            if frame_idx == 0:
                sl.hits = 2
            surviving.append(sl)

        self.slots = surviving

        out = []
        for s in self.slots:
            if require_confirm and s.hits < 2:
                continue
            out.append(
                {
                    "track_id": s.track_id,
                    "proto_id": s.proto_id,
                    "pos_world": s.world_pos(cam_x),
                    "status": s.status,
                    "occluded_by_id": s.occluded_by_id,
                }
            )
        return out


# ---------------------------------------------------------------------------
# Temporal simulator (paired RNG across variants)
# ---------------------------------------------------------------------------

def _is_fully_occluded_in_cam(target: tuple[float, float, float], t_rad: float, others: list[tuple[tuple[float, float, float], float]]) -> bool:
    tx, ty, tz = target
    tu0 = WIDTH / 2.0 + FOCAL_PX * (tx - t_rad) / tz
    tu1 = WIDTH / 2.0 + FOCAL_PX * (tx + t_rad) / tz
    tv0 = HEIGHT / 2.0 + FOCAL_PX * (ty - t_rad) / tz
    tv1 = HEIGHT / 2.0 + FOCAL_PX * (ty + t_rad) / tz
    for (ox, oy, oz), o_rad in others:
        if oz >= tz - 0.02:
            continue
        ou0 = WIDTH / 2.0 + FOCAL_PX * (ox - o_rad) / oz
        ou1 = WIDTH / 2.0 + FOCAL_PX * (ox + o_rad) / oz
        ov0 = HEIGHT / 2.0 + FOCAL_PX * (oy - o_rad) / oz
        ov1 = HEIGHT / 2.0 + FOCAL_PX * (oy + o_rad) / oz
        # Completely hidden behind closer square (with small 1-px detection margin).
        if ou0 <= tu0 + 1.5 and ou1 >= tu1 - 1.5 and ov0 <= tv0 + 1.5 and ov1 >= tv1 - 1.5:
            return True
    return False


def generate_sequence(rng: random.Random, scenario: str) -> tuple[list[float], list[list[GTObjectFrame]], list[list[Detection3D]]]:
    """Generate one 40-frame sequence: (cam_xs, gt_frames, det_frames)."""
    # Near occluder parameters (slightly wider so full occlusion lasts ~8-12 frames).
    near_z = rng.uniform(0.80, 0.95)
    far_z = rng.uniform(1.45, 1.85)
    near_y = rng.uniform(-0.04, 0.04)
    far_y = near_y * far_z / near_z + rng.uniform(-0.015, 0.015)

    # Near moves slowly around center; far sweeps straight behind it across t=[0, T].
    near_x0 = rng.uniform(-0.04, 0.04)
    near_vx = rng.uniform(-0.03, 0.03)
    far_dir = rng.choice((-1.0, 1.0))
    far_speed = rng.uniform(0.28, 0.36)
    far_x_mid = near_x0 * far_z / near_z
    far_x0 = far_x_mid - far_dir * far_speed * (0.5 * NUM_FRAMES * DT)

    near_rad = 0.085
    far_rad = 0.075

    if scenario == "identical_twins_cross":
        proto_near, proto_far = 0, 0
        # Bring depths closer so crossing is genuinely ambiguous without motion!
        near_z = rng.uniform(1.00, 1.15)
        far_z = near_z + rng.uniform(0.22, 0.34)
        far_y = near_y * far_z / near_z + rng.uniform(-0.012, 0.012)
        far_x_mid = near_x0 * far_z / near_z
        far_x0 = far_x_mid - far_dir * far_speed * (0.5 * NUM_FRAMES * DT)
    else:
        proto_near, proto_far = rng.sample((0, 1), k=2)

    if scenario == "camera_pan_occlusion":
        # Non-constant sinusoidal camera sway (like a robot head scanning left-right):
        # starts at 0 so both objects are visible initially, accelerates across the
        # occlusion window (breaking naive camera-frame constant-velocity tracking!).
        cam_amp = rng.choice((-1.0, 1.0)) * rng.uniform(0.14, 0.22)
        cam_vx = 0.0
        cam_x0 = 0.0
    else:
        cam_amp = 0.0
        cam_vx = 0.0
        cam_x0 = 0.0

    noise_std = 0.035 if scenario == "noisy_dropouts_and_clutter" else 0.015
    dropout_start = rng.randint(10, 16)
    dropout_len = rng.randint(2, 4)
    exit_frame = rng.randint(27, 30) if scenario == "noisy_dropouts_and_clutter" else NUM_FRAMES + 10

    cam_xs: list[float] = []
    gt_frames: list[list[GTObjectFrame]] = []
    det_frames: list[list[Detection3D]] = []

    for t in range(NUM_FRAMES):
        sec = t * DT
        if scenario == "camera_pan_occlusion":
            cam_x = cam_amp * math.sin(2.0 * math.pi * t / (NUM_FRAMES - 1))
        else:
            cam_x = cam_x0 + cam_vx * sec
        cam_xs.append(cam_x)

        nx = near_x0 + near_vx * sec
        fx = far_x0 + far_dir * far_speed * sec
        n_world = (nx, near_y, near_z)
        f_world = (fx, far_y, far_z)
        n_cam = (nx - cam_x, near_y, near_z)
        f_cam = (fx - cam_x, far_y, far_z)

        n_in = True
        f_in = t < exit_frame

        f_occ = f_in and _is_fully_occluded_in_cam(f_cam, far_rad, [(n_cam, near_rad)])
        n_occ = False

        gt_t = [
            GTObjectFrame(0, proto_near, n_world, n_cam, near_rad, n_occ, n_in),
            GTObjectFrame(1, proto_far, f_world, f_cam, far_rad, f_occ, f_in),
        ]
        gt_frames.append(gt_t)

        dets: list[Detection3D] = []
        for g in gt_t:
            if not g.is_in_scene or g.is_fully_occluded:
                continue
            # Transient dropout on far object in noisy scenario.
            if scenario == "noisy_dropouts_and_clutter" and g.gt_id == 1 and dropout_start <= t < dropout_start + dropout_len:
                continue
            # Check in-frame horizontally.
            u = WIDTH / 2.0 + FOCAL_PX * g.pos_cam[0] / g.pos_cam[2]
            if u < 4 or u > WIDTH - 4:
                continue
            jx = rng.gauss(0.0, noise_std)
            jy = rng.gauss(0.0, noise_std)
            jz = rng.gauss(0.0, noise_std * 1.3)
            dw = (g.pos_world[0] + jx, g.pos_world[1] + jy, max(0.3, g.pos_world[2] + jz))
            dc = (dw[0] - cam_x, dw[1], dw[2])
            dets.append(Detection3D(g.proto_id, dc, dw, g.radius_m, confidence=1.0, is_occluded=False))

        # Occasional random single-frame false-positive clutter in noisy scenario.
        if scenario == "noisy_dropouts_and_clutter" and rng.random() < 0.14:
            cx_w = rng.uniform(-0.45, 0.45)
            cy_w = rng.uniform(-0.22, 0.22)
            cz_w = rng.uniform(0.9, 1.9)
            dets.append(Detection3D(rng.choice((0, 1)), (cx_w - cam_x, cy_w, cz_w), (cx_w, cy_w, cz_w), 0.06, confidence=0.6))

        det_frames.append(dets)

    return cam_xs, gt_frames, det_frames


# ---------------------------------------------------------------------------
# Scoring (strict MOT-style ID switches, permanence, drift, reacquisition, ghosts)
# ---------------------------------------------------------------------------

def _score_sequence(
    gt_frames: list[list[GTObjectFrame]],
    pred_frames: list[list[dict]],
) -> dict:
    vis_tot = vis_hit = 0
    occ_tot = occ_hit = 0
    vis_errs: list[float] = []
    occ_errs: list[float] = []
    ghost_frames = 0

    last_assigned_tid: dict[int, int] = {}
    id_switches = 0

    # Track occlusion exit -> reacquisition time on GT far object (gt_id=1).
    in_occ = False
    occ_pre_tid: int | None = None
    reacq_wait: int | None = None
    reacq_samples: list[int] = []

    for gt_t, preds in zip(gt_frames, pred_frames):
        in_scene = [g for g in gt_t if g.is_in_scene]
        # Match predictions to in-scene GT objects within generous 0.25 m scoring gate.
        cost = np.full((len(in_scene), len(preds)), 99.0, dtype=np.float64)
        for gi, g in enumerate(in_scene):
            for pi, p in enumerate(preds):
                d = math.dist(g.pos_world, p["pos_world"])
                if d <= 0.25:
                    cost[gi, pi] = d
        pairs, _, unm_p = _assign_min_cost(cost, max_cost=0.25)

        # Count unmatched predictions after an object genuinely exited as ghost frames.
        if any(not g.is_in_scene for g in gt_t):
            ghost_frames += len(unm_p)

        gt_to_pred: dict[int, dict] = {in_scene[gi].gt_id: preds[pi] for gi, pi in pairs}

        for g in in_scene:
            p = gt_to_pred.get(g.gt_id)
            if g.is_fully_occluded:
                occ_tot += 1
                if p is not None:
                    # Permanence requires keeping the SAME persistent ID while hidden!
                    if g.gt_id not in last_assigned_tid or p["track_id"] == last_assigned_tid[g.gt_id]:
                        occ_hit += 1
                    occ_errs.append(math.dist(g.pos_world, p["pos_world"]))
            else:
                vis_tot += 1
                if p is not None:
                    vis_hit += 1
                    vis_errs.append(math.dist(g.pos_world, p["pos_world"]))
                    prev_tid = last_assigned_tid.get(g.gt_id)
                    if prev_tid is not None and p["track_id"] != prev_tid:
                        id_switches += 1
                    last_assigned_tid[g.gt_id] = p["track_id"]

            if g.gt_id == 1:
                if g.is_fully_occluded and not in_occ:
                    in_occ = True
                    occ_pre_tid = last_assigned_tid.get(1)
                elif (not g.is_fully_occluded) and in_occ:
                    in_occ = False
                    reacq_wait = 0
                if reacq_wait is not None and not g.is_fully_occluded:
                    if p is not None and (occ_pre_tid is None or p["track_id"] == occ_pre_tid):
                        reacq_samples.append(reacq_wait)
                        reacq_wait = None
                    else:
                        reacq_wait += 1

    return {
        "vis_tot": vis_tot,
        "vis_hit": vis_hit,
        "occ_tot": occ_tot,
        "occ_hit": occ_hit,
        "vis_errs": vis_errs,
        "occ_errs": occ_errs,
        "id_switches": id_switches,
        "reacq_samples": reacq_samples,
        "ghost_frames": ghost_frames,
    }


def evaluate(seed: int, sequences: int) -> dict:
    results: dict = {}
    for scenario in SCENARIOS:
        rng = random.Random(seed)
        seq_data = [generate_sequence(rng, scenario) for _ in range(sequences)]
        scen_res: dict = {}

        for variant in VARIANTS:
            vis_tot = vis_hit = occ_tot = occ_hit = 0
            vis_errs: list[float] = []
            occ_errs: list[float] = []
            id_sw_total = 0
            reacq_all: list[int] = []
            ghost_total = 0

            for cam_xs, gt_frames, det_frames in seq_data:
                tracker = WorldStateTracker(variant)
                preds = [tracker.step(dets, cx, t) for t, (dets, cx) in enumerate(zip(det_frames, cam_xs))]
                sc = _score_sequence(gt_frames, preds)
                vis_tot += sc["vis_tot"]
                vis_hit += sc["vis_hit"]
                occ_tot += sc["occ_tot"]
                occ_hit += sc["occ_hit"]
                vis_errs.extend(sc["vis_errs"])
                occ_errs.extend(sc["occ_errs"])
                id_sw_total += sc["id_switches"]
                reacq_all.extend(sc["reacq_samples"])
                ghost_total += sc["ghost_frames"]

            scen_res[variant] = {
                "visible_coverage": vis_hit / vis_tot if vis_tot else 0.0,
                "occlusion_permanence": occ_hit / occ_tot if occ_tot else 0.0,
                "id_switches_per_seq": id_sw_total / sequences,
                "visible_med_err_m": statistics.median(vis_errs) if vis_errs else None,
                "occluded_med_err_m": statistics.median(occ_errs) if occ_errs else None,
                "occluded_p90_err_m": sorted(occ_errs)[math.ceil(0.9 * len(occ_errs)) - 1] if occ_errs else None,
                "mean_reacq_frames": statistics.mean(reacq_all) if reacq_all else None,
                "ghost_frames_per_seq": ghost_total / sequences,
            }
        results[scenario] = scen_res
    return results


# ---------------------------------------------------------------------------
# End-to-end Modules 1 + 2 + 3 smoke check from RAW STEREO RGB!
# ---------------------------------------------------------------------------

def run_e2e_rgb_demo(seed: int = 7, baseline_m: float = 0.12) -> dict:
    """Render a 16-frame raw stereo RGB sequence, run Module 1 + Module 2 on each
    frame pair, feed the resulting 3D detections into Module 3's ObjectFile world
    state, and score persistent tracking!
    """
    from perception import stereo_stream as M2

    tracker = WorldStateTracker("world_state_persistent", dt=0.05)
    prototypes = H.DISTINCT_PROTOTYPES
    vis_tot = vis_hit = occ_tot = occ_hit = id_sw = 0
    last_tid: dict[int, int] = {}
    occ_errs: list[float] = []
    vis_errs: list[float] = []

    for t in range(16):
        sec = t * 0.05
        n_world = (0.0, 0.0, 0.85)
        # Far square sweeps cleanly behind near square (fully occluded around frames 6-10).
        f_world = (-0.28 + 0.72 * sec, 0.0, 1.55)
        scene = (
            H.SceneObject(prototypes[0], n_world, 0.14),
            H.SceneObject(prototypes[1], f_world, 0.13),
        )
        l_rgb, l_gt = H.render(scene, 0.0, noise_std=4.0, noise_seed=seed + 5000 + t * 2)
        r_rgb, _ = H.render(scene, baseline_m, noise_std=4.0, noise_seed=seed + 5001 + t * 2)

        stereo_out = M2.run_stereo_filtered_lrc(l_rgb, r_rgb)
        fused = M2.extract_fused_objects(l_rgb, prototypes, stereo_out, baseline_m)

        dets = [
            Detection3D(
                proto_id=o["proto_id"],
                pos_cam=o["center_3d"],
                pos_world=o["center_3d"],
                est_radius_m=0.075,
                confidence=1.0,
                is_occluded=o["is_occluded"],
            )
            for o in fused
        ]
        preds = tracker.step(dets, cam_x=0.0, frame_idx=t)

        for r_idx, g in l_gt.items():
            is_hid = g.visible_pixels < 12
            matches = [p for p in preds if math.dist(p["pos_world"], g.center) <= 0.25]
            best = min(matches, key=lambda p: math.dist(p["pos_world"], g.center)) if matches else None
            if is_hid:
                occ_tot += 1
                if best is not None and (r_idx not in last_tid or best["track_id"] == last_tid[r_idx]):
                    occ_hit += 1
                    occ_errs.append(math.dist(best["pos_world"], g.center))
            else:
                vis_tot += 1
                if best is not None:
                    vis_hit += 1
                    vis_errs.append(math.dist(best["pos_world"], g.center))
                    if r_idx in last_tid and best["track_id"] != last_tid[r_idx]:
                        id_sw += 1
                    last_tid[r_idx] = best["track_id"]

    return {
        "frames": 16,
        "visible_coverage": vis_hit / max(1, vis_tot),
        "occlusion_frames": occ_tot,
        "occlusion_permanence": occ_hit / max(1, occ_tot) if occ_tot else None,
        "id_switches": id_sw,
        "visible_med_err_m": statistics.median(vis_errs) if vis_errs else None,
        "occluded_med_err_m": statistics.median(occ_errs) if occ_errs else None,
    }


# ---------------------------------------------------------------------------
# Diagnostic plot (PIL)
# ---------------------------------------------------------------------------

def save_diagnostic_figure(path: str, seed: int = 7) -> None:
    """Save a crisp 2-panel trajectory plot (X vs frame t) on `full_occlusion_pass`
    and `camera_pan_occlusion`, comparing GT, raw detections, and persistent ObjectFile!
    """
    from PIL import Image, ImageDraw

    W, H_PAN = 520, 260
    pad = 42
    out = Image.new("RGB", (W * 2 + 20, H_PAN + 60), (14, 16, 22))
    od = ImageDraw.Draw(out)

    for p_idx, (scenario, title) in enumerate(
        [
            ("full_occlusion_pass", "1. Full Occlusion Pass (world X vs frame)"),
            ("camera_pan_occlusion", "2. Camera Pan + Occlusion (world X vs frame)"),
        ]
    ):
        rng = random.Random(seed)
        cam_xs, gt_frames, det_frames = generate_sequence(rng, scenario)
        tr_good = WorldStateTracker("world_state_persistent")
        tr_no_ego = WorldStateTracker("world_no_ego")
        preds_good = [tr_good.step(d, cx, t) for t, (d, cx) in enumerate(zip(det_frames, cam_xs))]
        preds_no_ego = [tr_no_ego.step(d, cx, t) for t, (d, cx) in enumerate(zip(det_frames, cam_xs))]

        ox = p_idx * (W + 20)
        od.text((ox + 16, 12), title, fill=(235, 240, 248))

        def _px(t: float, x_m: float) -> tuple[float, float]:
            sx = ox + pad + (t / (NUM_FRAMES - 1)) * (W - 2 * pad)
            sy = 42 + (0.55 - x_m) / 1.10 * (H_PAN - 36)
            return sx, sy

        # Draw shaded band where far object is completely occluded!
        occ_ts = [t for t, gts in enumerate(gt_frames) if gts[1].is_fully_occluded]
        if occ_ts:
            x0, _ = _px(min(occ_ts), 0.0)
            x1, _ = _px(max(occ_ts), 0.0)
            od.rectangle((x0, 42, x1, 42 + H_PAN - 36), fill=(48, 30, 38))
            od.text((x0 + 2, 46), "HIDDEN", fill=(235, 140, 150))

        # Plot border
        od.rectangle((ox + pad, 42, ox + W - pad, 42 + H_PAN - 36), outline=(70, 78, 92), width=1)
        od.text((ox + 6, 42), "+0.55m", fill=(160, 170, 185))
        od.text((ox + 6, 42 + H_PAN - 48), "-0.55m", fill=(160, 170, 185))
        od.text((ox + pad, H_PAN + 14), "t=0", fill=(160, 170, 185))
        od.text((ox + W - pad - 24, H_PAN + 14), f"t={NUM_FRAMES-1}", fill=(160, 170, 185))

        # Ground-truth trajectories (solid gray/white)
        for gt_id, col in ((0, (190, 195, 210)), (1, (255, 255, 255))):
            pts = [_px(t, gts[gt_id].pos_world[0]) for t, gts in enumerate(gt_frames)]
            od.line(pts, fill=col, width=2)

        # No-ego predictions in camera-pan panel (orange dots)
        if scenario == "camera_pan_occlusion":
            for t, preds in enumerate(preds_no_ego):
                for p in preds:
                    px, py = _px(t, p["pos_world"][0])
                    od.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(245, 130, 60))

        # Persistent ObjectFile predictions (cyan = visible, magenta = OCCLUDED predicted!)
        for t, preds in enumerate(preds_good):
            for p in preds:
                px, py = _px(t, p["pos_world"][0])
                col = (255, 90, 220) if p["status"] == "occluded_predicted" else (70, 235, 255)
                r = 3 if p["status"] == "occluded_predicted" else 2
                od.ellipse((px - r, py - r, px + r, py + r), fill=col)

        od.text((ox + pad, H_PAN + 34), "White=GT  Cyan=Visible  Magenta=Predicted while hidden", fill=(185, 200, 220))
        if scenario == "camera_pan_occlusion":
            od.text((ox + pad + 305, H_PAN + 34), "Orange=No ego-motion", fill=(245, 150, 90))

    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sequences", type=int, default=60, help="Sequences per scenario")
    parser.add_argument("--save-figure", type=str, default=None)
    parser.add_argument("--e2e-demo", action="store_true", help="Also run 16-frame raw RGB M1+M2+M3 test")
    args = parser.parse_args()

    payload = {
        "seed": args.seed,
        "sequences_per_scenario": args.sequences,
        "frames_per_sequence": NUM_FRAMES,
        "dt_s": DT,
        "results": evaluate(args.seed, args.sequences),
    }
    if args.e2e_demo:
        payload["e2e_rgb_m1_m2_m3"] = run_e2e_rgb_demo(args.seed)
    if args.save_figure:
        save_diagnostic_figure(args.save_figure, args.seed)
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
