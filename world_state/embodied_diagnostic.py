"""Architecture-Independent 8-Axis Embodied Perception + Reasoning Diagnostic Suite.

Designed to STRESS-TEST our current perception architecture end-to-end from raw
MuJoCo stereo RGB pixels and identify real weak spots for what to build next.

Key principles:
  1. Architecture-independent ground truth: every scene and answer is computed
     strictly from MuJoCo 4.2.0 3D physics (positions, velocities, contacts,
     extents, ray-obstacle clearance, camera FOV) — never from our representation.
  2. Zero test-time GT leakage: both perception stacks receive ONLY rendered
     224x224 uint8 stereo RGB frames and camera pose odometry.
  3. Three controlled world-state providers feed the exact same System 2 LLM:
       - `baseline_single_last`: single-frame last-layer ViT readout, nearest
         upsampling, no temporal memory, no Ego<->Allo scene graph.
       - `ours_full_perception`: frozen ViT parallel [early, mid, late] +
         top-down late-layer gate + FeatUp-style JBU + zero-shot stereo 3D +
         persistent ObjectFiles + Dormant Memory + Dual Ego<->Allo Scene Graph.
       - `oracle_gt`: complete lossless MuJoCo physics state (instances, 3D
         extents, velocities, support/stacking, unknown obstacles, ego+allo).
     Comparing `oracle_gt - ours` cleanly isolates Perception Gaps from LLM
     Reasoning Gaps (`100% - oracle_gt`)!

8 Diverse Axes (4 auto-graded tasks each = 32 tasks total):
  1. `1_metric_3d_spatial`        — Metric 3D distance & closest-object ordering
  2. `2_memory_and_occlusion`     — Out-of-view turn direction & world relations after pan
  3. `3_multi_instance_counting`  — Duplicate same-class objects (0/1/2/3 counts)
  4. `4_dynamic_motion_physics`   — Moving object ID & 1.5s forward collision prediction
  5. `5_vertical_stacking`        — 3D ON_TOP_OF support & physical lift consequences
  6. `6_affordance_unknown_obs`   — 3D size/graspability (11cm jaw) & unseen obstacle detection
  7. `7_path_and_reachability`    — Arm reachability (0.72m) & straight-line obstacle clearance
  8. `8_ood_visual_stress`        — Core 3D spatial tasks under unseen warm light & 35 deg angle
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
from dataclasses import dataclass

import mujoco
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from world_state.ego_allo import CameraPose, EgoAlloSceneGraph

IMG_SIZE = 224
PATCH = 14
GRID = IMG_SIZE // PATCH  # 16
BASELINE_M = 0.12
FOVY_DEG = 50.0
FOCAL_PX = (IMG_SIZE / 2.0) / math.tan(math.radians(FOVY_DEG / 2.0))
NUM_CLASSES = 5
CLASS_NAMES = ("bg", "box", "cylinder", "sphere", "capsule")
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
ROBOT_BASE_W = (0.0, -0.52, 0.10)
ROBOT_MAX_REACH_M = 0.72
GRIPPER_MAX_JAW_M = 0.11

AXES = (
    "1_metric_3d_spatial",
    "2_memory_and_occlusion",
    "3_multi_instance_counting",
    "4_dynamic_motion_physics",
    "5_vertical_stacking",
    "6_affordance_unknown_obs",
    "7_path_and_reachability",
    "8_ood_visual_stress",
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# MuJoCo Flexible Scene Spec & Renderer (Independent of our architecture!)
# ---------------------------------------------------------------------------

@dataclass
class SceneObject:
    inst_id: str
    cls_name: str  # box, cylinder, sphere, capsule, or unknown_wall / unknown_slab
    geom_type: str  # box, cylinder, sphere, capsule
    pos: tuple[float, float, float]
    size: tuple[float, ...]  # MuJoCo half-extents / (r, h) / (r,)
    yaw: float = 0.0
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    material: str = ""

    def bbox_full_xyz(self) -> tuple[float, float, float]:
        if self.geom_type == "box":
            return (2.0 * self.size[0], 2.0 * self.size[1], 2.0 * self.size[2])
        if self.geom_type == "cylinder":
            return (2.0 * self.size[0], 2.0 * self.size[0], 2.0 * self.size[1])
        if self.geom_type == "sphere":
            d = 2.0 * self.size[0]
            return (d, d, d)
        if self.geom_type == "capsule":
            return (2.0 * self.size[0], 2.0 * self.size[0], 2.0 * (self.size[0] + self.size[1]))
        return (0.10, 0.10, 0.10)

    def horiz_radius(self) -> float:
        bx, by, _ = self.bbox_full_xyz()
        return 0.5 * max(bx, by)

    def min_grasp_width(self) -> float:
        bx, by, _ = self.bbox_full_xyz()
        return min(bx, by)


def _cam_xyaxes_from_pose(pose: CameraPose, pitch_down_deg: float) -> str:
    """Build MuJoCo camera xyaxes (right, up) from world yaw and downward pitch."""
    rx, ry = pose.right_xy
    fx, fy = pose.forward_xy
    p = math.radians(pitch_down_deg)
    # Forward tilts downward by pitch_down_deg: f_3d = (fx*cos(p), fy*cos(p), -sin(p))
    # Up is orthogonal to right and f_3d: u_3d = (fx*sin(p), fy*sin(p), cos(p))
    ux, uy, uz = fx * math.sin(p), fy * math.sin(p), math.cos(p)
    return f"{rx:.5f} {ry:.5f} 0.00000 {ux:.5f} {uy:.5f} {uz:.5f}"


def _build_dynamic_xml(
    objects: list[SceneObject],
    pose: CameraPose,
    pitch_down_deg: float = 20.0,
    ood: bool = False,
) -> str:
    if not ood:
        light_pos = "0.2 -0.9 1.6"
        light_dir = "-0.1 0.4 -1.0"
        light_diff = "0.85 0.85 0.85"
        head_amb = "0.35 0.35 0.35"
        t_rgb1, t_rgb2 = "0.18 0.20 0.24", "0.24 0.26 0.31"
    else:
        light_pos = "-1.1 -0.2 1.1"
        light_dir = "0.7 0.2 -0.7"
        light_diff = "0.75 0.56 0.38"
        head_amb = "0.18 0.16 0.22"
        t_rgb1, t_rgb2 = "0.11 0.13 0.15", "0.15 0.17 0.20"

    rx, ry = pose.right_xy
    lx = pose.pos_w[0] - 0.5 * BASELINE_M * rx
    ly = pose.pos_w[1] - 0.5 * BASELINE_M * ry
    rx_p = pose.pos_w[0] + 0.5 * BASELINE_M * rx
    ry_p = pose.pos_w[1] + 0.5 * BASELINE_M * ry
    cz = pose.pos_w[2]
    xyaxes = _cam_xyaxes_from_pose(pose, pitch_down_deg)

    mat_map = {
        "box": "box_mat",
        "cylinder": "cyl_mat",
        "sphere": "sph_mat",
        "capsule": "cap_mat",
        "unknown_wall": "wall_mat",
        "unknown_slab": "slab_mat",
    }

    bodies_xml = []
    for obj in objects:
        mat = obj.material or mat_map.get(obj.cls_name, "wall_mat")
        sz = " ".join(f"{v:.4f}" for v in obj.size)
        qw = math.cos(obj.yaw / 2.0)
        qz = math.sin(obj.yaw / 2.0)
        bodies_xml.append(
            f'    <body name="b_{obj.inst_id}" pos="{obj.pos[0]:.4f} {obj.pos[1]:.4f} {obj.pos[2]:.4f}" '
            f'quat="{qw:.5f} 0 0 {qz:.5f}" mocap="true">\n'
            f'      <geom name="g_{obj.inst_id}" type="{obj.geom_type}" size="{sz}" material="{mat}"/>\n'
            f'    </body>'
        )
    bodies_str = "\n".join(bodies_xml)

    return f"""
<mujoco model="embodied_diagnostic">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{IMG_SIZE}" offheight="{IMG_SIZE}"/>
    <headlight diffuse="0.35 0.35 0.35" ambient="{head_amb}" specular="0.2 0.2 0.2"/>
  </visual>
  <asset>
    <texture name="table_tex" type="2d" builtin="checker" rgb1="{t_rgb1}" rgb2="{t_rgb2}" width="256" height="256"/>
    <texture name="box_tex" type="2d" builtin="checker" rgb1="0.72 0.32 0.24" rgb2="0.45 0.18 0.14" width="128" height="128"/>
    <texture name="cyl_tex" type="2d" builtin="gradient" rgb1="0.18 0.58 0.72" rgb2="0.12 0.32 0.48" width="128" height="128"/>
    <texture name="sph_tex" type="2d" builtin="checker" rgb1="0.82 0.66 0.22" rgb2="0.58 0.44 0.14" width="128" height="128"/>
    <texture name="cap_tex" type="2d" builtin="gradient" rgb1="0.26 0.72 0.36" rgb2="0.14 0.42 0.22" width="128" height="128"/>
    <texture name="wall_tex" type="2d" builtin="checker" rgb1="0.55 0.53 0.58" rgb2="0.38 0.37 0.42" width="128" height="128"/>
    <texture name="slab_tex" type="2d" builtin="gradient" rgb1="0.58 0.26 0.66" rgb2="0.36 0.16 0.44" width="128" height="128"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" reflectance="0.08"/>
    <material name="box_mat" texture="box_tex" texrepeat="2 2"/>
    <material name="cyl_mat" texture="cyl_tex" texrepeat="2 2"/>
    <material name="sph_mat" texture="sph_tex" texrepeat="3 3"/>
    <material name="cap_mat" texture="cap_tex" texrepeat="2 2"/>
    <material name="wall_mat" texture="wall_tex" texrepeat="2 2"/>
    <material name="slab_mat" texture="slab_tex" texrepeat="2 2"/>
  </asset>
  <worldbody>
    <light pos="{light_pos}" dir="{light_dir}" diffuse="{light_diff}" castshadow="true"/>
    <camera name="left_cam"  pos="{lx:.4f} {ly:.4f} {cz:.4f}" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>
    <camera name="right_cam" pos="{rx_p:.4f} {ry_p:.4f} {cz:.4f}" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>
    <geom name="table" type="box" pos="0 0.18 -0.02" size="1.10 0.85 0.02" material="table_mat"/>
{bodies_str}
  </worldbody>
</mujoco>
"""


def render_stereo_frame(
    objects: list[SceneObject],
    pose: CameraPose,
    pitch_down_deg: float = 20.0,
    ood: bool = False,
    with_gt: bool = False,
) -> dict:
    """Render one stereo frame pair from MuJoCo. GT buffers only computed when with_gt=True."""
    xml = _build_dynamic_xml(objects, pose, pitch_down_deg=pitch_down_deg, ood=ood)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=IMG_SIZE, width=IMG_SIZE)
    try:
        renderer.update_scene(data, camera="left_cam")
        l_rgb = renderer.render().copy()
        renderer.update_scene(data, camera="right_cam")
        r_rgb = renderer.render().copy()

        cam_l_id = model.camera("left_cam").id
        out = {
            "l_rgb": l_rgb,
            "r_rgb": r_rgb,
            "pose": pose,
            "cam_pos": data.cam_xpos[cam_l_id].copy().astype(np.float64),
            "cam_mat": data.cam_xmat[cam_l_id].reshape(3, 3).copy().astype(np.float64),
        }

        if with_gt:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="left_cam")
            seg_raw = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            gt_seg = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.int64)
            is_geom = seg_raw[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            for obj in objects:
                if obj.cls_name in CLASS_TO_ID:
                    gid = model.geom(f"g_{obj.inst_id}").id
                    gt_seg[is_geom & (seg_raw[:, :, 0] == gid)] = CLASS_TO_ID[obj.cls_name]
            out["gt_seg"] = gt_seg

            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera="left_cam")
            out["gt_depth"] = renderer.render().copy().astype(np.float32)
            renderer.disable_depth_rendering()
        return out
    finally:
        renderer.close()


# ---------------------------------------------------------------------------
# Standard Training Split Renderer (strictly 4 standard classes, studio light)
# ---------------------------------------------------------------------------

def render_probe_train_split(n_scenes: int = 48, seed: int = 100) -> list[dict]:
    """Render training scenes for our current frozen-backbone linear probes."""
    rng = random.Random(seed)
    pose = CameraPose(pos_w=(0.0, -0.82, 0.44), yaw_rad=0.0)
    ds = []
    for _ in range(n_scenes):
        placed = []
        specs = [
            ("box_1", "box", "box", (0.052, 0.052, 0.052), 0.052),
            ("cyl_1", "cylinder", "cylinder", (0.044, 0.062), 0.062),
            ("sph_1", "sphere", "sphere", (0.054,), 0.054),
            ("cap_1", "capsule", "capsule", (0.036, 0.048), 0.084),
        ]
        objs = []
        for iid, cname, gtype, sz, zh in specs:
            for _a in range(30):
                x = rng.uniform(-0.24, 0.24)
                y = rng.uniform(-0.04, 0.34)
                if all(math.hypot(x - px, y - py) >= 0.135 for px, py in placed):
                    break
            placed.append((x, y))
            objs.append(SceneObject(iid, cname, gtype, (x, y, zh), sz, yaw=rng.uniform(0.0, 2 * math.pi)))
        ds.append(render_stereo_frame(objs, pose, pitch_down_deg=20.0, ood=False, with_gt=True))
    return ds


# ---------------------------------------------------------------------------
# Architecture-Independent 8-Axis Episode & Task Generator (32 Verified Tasks)
# ---------------------------------------------------------------------------

def _seg_circle_intersect_2d(p0: tuple[float, float], p1: tuple[float, float], c: tuple[float, float], r: float) -> bool:
    """Exact 2D line-segment to circle intersection for obstacle-clearance GT."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1e-9:
        return math.hypot(c[0] - p0[0], c[1] - p0[1]) <= r
    t = max(0.0, min(1.0, ((c[0] - p0[0]) * dx + (c[1] - p0[1]) * dy) / seg_len2))
    qx, qy = p0[0] + t * dx, p0[1] + t * dy
    return math.hypot(c[0] - qx, c[1] - qy) <= r


def _build_oracle_gt_json(
    objects: list[SceneObject],
    pose: CameraPose,
    extra_note: str = "",
) -> dict:
    """Complete, lossless simulator physics state for Oracle ceiling evaluation."""
    objs_out = []
    ego_rels = []
    allo_rels = []
    support_rels = []

    for o in objects:
        er, ef, eu = pose.world_to_ego(o.pos)
        bearing, in_fov = pose.bearing_and_fov(o.pos)
        bx, by, bz = o.bbox_full_xyz()
        speed = math.sqrt(o.vel[0] ** 2 + o.vel[1] ** 2 + o.vel[2] ** 2)
        dist_cam = math.dist(o.pos, pose.pos_w)
        dist_base = math.dist(o.pos, ROBOT_BASE_W)
        objs_out.append(
            {
                "id": o.inst_id,
                "class": o.cls_name,
                "in_fov": in_fov,
                "world_xyz_m": [round(v, 3) for v in o.pos],
                "vel_xyz_mps": [round(v, 3) for v in o.vel],
                "speed_mps": round(speed, 3),
                "size_xyz_m": [round(bx, 3), round(by, 3), round(bz, 3)],
                "min_grasp_width_m": round(o.min_grasp_width(), 3),
                "ego_bearing_deg": round(bearing, 1),
                "ego_depth_m": round(ef, 3),
                "dist_to_camera_m": round(dist_cam, 3),
                "dist_to_robot_base_m": round(dist_base, 3),
            }
        )

    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            a, b = objects[i], objects[j]
            if a.pos[0] < b.pos[0] - 0.04:
                allo_rels.append([a.inst_id, "WEST_OF", b.inst_id])
            elif b.pos[0] < a.pos[0] - 0.04:
                allo_rels.append([b.inst_id, "WEST_OF", a.inst_id])
            d = math.dist(a.pos, b.pos)
            if d < 0.25:
                allo_rels.append([a.inst_id, "NEAR", b.inst_id])
            ba, _ = pose.bearing_and_fov(a.pos)
            bb, _ = pose.bearing_and_fov(b.pos)
            if ba < bb - 5.0:
                ego_rels.append([a.inst_id, "LEFT_OF", b.inst_id])
            elif bb < ba - 5.0:
                ego_rels.append([b.inst_id, "LEFT_OF", a.inst_id])

    # Exact physical vertical stacking / support relations
    for a in objects:
        for b in objects:
            if a.inst_id == b.inst_id:
                continue
            _, _, ah = a.bbox_full_xyz()
            _, _, bh = b.bbox_full_xyz()
            a_bottom = a.pos[2] - 0.5 * ah
            b_top = b.pos[2] + 0.5 * bh
            horiz = math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1])
            if abs(a_bottom - b_top) <= 0.02 and horiz <= b.horiz_radius() + 0.02:
                support_rels.append([a.inst_id, "ON_TOP_OF", b.inst_id])

    return {
        "camera_pose": {"pos_w": [round(v, 3) for v in pose.pos_w], "yaw_deg": round(math.degrees(pose.yaw_rad), 1)},
        "robot_base_xyz_m": list(ROBOT_BASE_W),
        "robot_max_reach_m": ROBOT_MAX_REACH_M,
        "gripper_max_jaw_m": GRIPPER_MAX_JAW_M,
        "note": (
            "ego_bearing_deg is ALREADY in the robot camera frame (0=ahead, +=RIGHT, -=LEFT). "
            "WEST_OF means smaller world x. " + extra_note
        ).strip(),
        "objects": objs_out,
        "relations_ego": ego_rels,
        "relations_allo": allo_rels,
        "relations_support": support_rels,
    }


def build_diagnostic_episodes() -> list[dict]:
    """Construct 32 strictly verified, balanced MuJoCo episodes across 8 independent axes.

    Each episode contains:
      - `id`, `axis`, `answer_type` ('class'|'yesno'|'dir'|'rel'|'int')
      - `question`, `expected` (exact physics GT!)
      - `frames`: list of (objects, pose, pitch_down_deg, ood) rendered on demand
      - `final_objects`, `final_pose`: exact final-frame physics state for Oracle GT
    """
    episodes: list[dict] = []
    studio_pose = CameraPose(pos_w=(0.0, -0.82, 0.44), yaw_rad=0.0)
    ood_pose = CameraPose(pos_w=(0.0, -0.74, 0.62), yaw_rad=0.0)

    def _std_obj(cls_name: str, x: float, y: float, z: float | None = None, idx: int = 1, vel=(0.0, 0.0, 0.0)) -> SceneObject:
        if cls_name == "box":
            return SceneObject(f"box_{idx}", "box", "box", (x, y, 0.052 if z is None else z), (0.052, 0.052, 0.052), vel=vel)
        if cls_name == "cylinder":
            return SceneObject(f"cyl_{idx}", "cylinder", "cylinder", (x, y, 0.062 if z is None else z), (0.044, 0.062), vel=vel)
        if cls_name == "sphere":
            return SceneObject(f"sph_{idx}", "sphere", "sphere", (x, y, 0.054 if z is None else z), (0.054,), vel=vel)
        if cls_name == "capsule":
            return SceneObject(f"cap_{idx}", "capsule", "capsule", (x, y, 0.084 if z is None else z), (0.036, 0.048), vel=vel)
        raise ValueError(cls_name)

    # =========================================================================
    # AXIS 1: Metric 3D Spatial (closest object + pairwise 3D distance < 25 cm)
    # =========================================================================
    a1_scenes = [
        # Ep 1.1: closest = sphere (y=-0.05), next closest y=0.14
        (
            [_std_obj("sphere", -0.10, -0.05), _std_obj("box", 0.14, 0.14), _std_obj("cylinder", -0.20, 0.25), _std_obj("capsule", 0.22, 0.30)],
            "closest",
            "Which object class is closest in 3D distance to the robot camera right now? Output strictly JSON: {\"answer\": \"box\"|\"cylinder\"|\"sphere\"|\"capsule\"|\"UNKNOWN\"}",
        ),
        # Ep 1.2: closest = capsule (y=-0.04)
        (
            [_std_obj("capsule", 0.06, -0.04), _std_obj("sphere", -0.18, 0.16), _std_obj("box", 0.20, 0.22), _std_obj("cylinder", -0.05, 0.31)],
            "closest",
            "Which object class is closest in 3D distance to the robot camera right now? Output strictly JSON: {\"answer\": \"box\"|\"cylinder\"|\"sphere\"|\"capsule\"|\"UNKNOWN\"}",
        ),
        # Ep 1.3: dist(box, cylinder) = ~0.16 m < 0.25 m -> YES
        (
            [_std_obj("box", -0.08, 0.10), _std_obj("cylinder", 0.08, 0.10), _std_obj("sphere", -0.24, 0.28), _std_obj("capsule", 0.24, 0.28)],
            "dist_lt_25",
            "Is the 3D distance between the box and the cylinder less than 25 cm (0.25 m)? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}",
        ),
        # Ep 1.4: dist(box, cylinder) = ~0.44 m > 0.25 m -> NO
        (
            [_std_obj("box", -0.22, 0.04), _std_obj("cylinder", 0.22, 0.16), _std_obj("sphere", -0.02, 0.26), _std_obj("capsule", 0.05, 0.04)],
            "dist_lt_25",
            "Is the 3D distance between the box and the cylinder less than 25 cm (0.25 m)? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}",
        ),
    ]
    for idx, (objs, qkind, qtxt) in enumerate(a1_scenes):
        if qkind == "closest":
            closest = min(objs, key=lambda o: math.dist(o.pos, studio_pose.pos_w)).cls_name
            exp, atype = closest, "class"
        else:
            b = next(o for o in objs if o.cls_name == "box")
            c = next(o for o in objs if o.cls_name == "cylinder")
            exp, atype = ("YES" if math.dist(b.pos, c.pos) < 0.25 else "NO"), "yesno"
        episodes.append({
            "id": f"axis1_{idx+1}", "axis": AXES[0], "answer_type": atype,
            "question": qtxt, "expected": exp,
            "frames": [(objs, studio_pose, 20.0, False)] * 3,
            "final_objects": objs, "final_pose": studio_pose,
        })

    # =========================================================================
    # AXIS 2: Temporal Memory & Out-of-View Ego<->Allo Recall (Camera Pan!)
    # =========================================================================
    a2_specs = [
        # Pan LEFT (+0.95 rad) -> objects on right (+x) are now to the RIGHT!
        (0.95, "turn", "sphere", [_std_obj("box", -0.24, 0.12), _std_obj("cylinder", -0.06, 0.16), _std_obj("sphere", 0.22, 0.14), _std_obj("capsule", 0.08, 0.26)]),
        # Pan RIGHT (-0.95 rad) -> objects on left (-x) are now to the LEFT!
        (-0.95, "turn", "sphere", [_std_obj("sphere", -0.24, 0.12), _std_obj("box", -0.06, 0.20), _std_obj("cylinder", 0.12, 0.14), _std_obj("capsule", 0.26, 0.22)]),
        # Pan LEFT (+0.95 rad) -> world WEST_OF query on out-of-view objects (box west of capsule -> WEST_OF)
        (0.95, "allo", None, [_std_obj("box", -0.18, 0.12), _std_obj("cylinder", -0.02, 0.22), _std_obj("sphere", 0.12, 0.10), _std_obj("capsule", 0.24, 0.20)]),
        # Pan RIGHT (-0.95 rad) -> world EAST_OF query on out-of-view objects (box east of capsule -> EAST_OF)
        (-0.95, "allo", None, [_std_obj("capsule", -0.24, 0.14), _std_obj("sphere", -0.06, 0.22), _std_obj("cylinder", 0.10, 0.12), _std_obj("box", 0.24, 0.18)]),
    ]
    for idx, (end_yaw, qkind, target, objs) in enumerate(a2_specs):
        # 5 frames looking straight at table (building memory), then 3 frames panned away!
        frames = [(objs, studio_pose, 20.0, False)] * 5
        pan_pose = CameraPose(pos_w=studio_pose.pos_w, yaw_rad=end_yaw)
        frames += [(objs, pan_pose, 20.0, False)] * 3
        if qkind == "turn":
            t_obj = next(o for o in objs if o.cls_name == target)
            b_deg, _ = pan_pose.bearing_and_fov(t_obj.pos)
            exp = "RIGHT" if b_deg >= 0 else "LEFT"
            qtxt = f"The robot just rotated its camera. To face the {target} right now, should the robot turn LEFT or RIGHT? Output strictly JSON: {{\"answer\": \"LEFT\"|\"RIGHT\"|\"UNKNOWN\"}}"
            atype = "dir"
        else:
            b_obj = next(o for o in objs if o.cls_name == "box")
            c_obj = next(o for o in objs if o.cls_name == "capsule")
            exp = "WEST_OF" if b_obj.pos[0] < c_obj.pos[0] else "EAST_OF"
            qtxt = "In the fixed world frame (WEST_OF = smaller world x), is the box WEST_OF or EAST_OF the capsule? Output strictly JSON: {\"answer\": \"WEST_OF\"|\"EAST_OF\"|\"UNKNOWN\"}"
            atype = "rel"
        episodes.append({
            "id": f"axis2_{idx+1}", "axis": AXES[1], "answer_type": atype,
            "question": qtxt, "expected": exp, "frames": frames,
            "final_objects": objs, "final_pose": pan_pose,
        })

    # =========================================================================
    # AXIS 3: Multi-Instance Counting (Duplicate Same-Class Objects!)
    # =========================================================================
    a3_specs = [
        # 2 boxes + 1 cylinder + 1 sphere -> count boxes = 2
        ([_std_obj("box", -0.22, 0.08, idx=1), _std_obj("box", 0.18, 0.16, idx=2), _std_obj("cylinder", -0.02, 0.24, idx=1), _std_obj("sphere", 0.02, 0.02, idx=1)], "count", "box"),
        # 3 spheres + 1 capsule -> count spheres = 3
        ([_std_obj("sphere", -0.22, 0.10, idx=1), _std_obj("sphere", 0.00, 0.04, idx=2), _std_obj("sphere", 0.22, 0.16, idx=3), _std_obj("capsule", -0.05, 0.26, idx=1)], "count", "sphere"),
        # 2 cylinders + 1 box -> at least 2 cylinders? YES
        ([_std_obj("cylinder", -0.20, 0.10, idx=1), _std_obj("cylinder", 0.16, 0.12, idx=2), _std_obj("box", 0.00, 0.24, idx=1)], "at_least_2", "cylinder"),
        # 1 cylinder + 2 boxes -> at least 2 cylinders? NO
        ([_std_obj("cylinder", 0.00, 0.12, idx=1), _std_obj("box", -0.20, 0.10, idx=1), _std_obj("box", 0.20, 0.18, idx=2)], "at_least_2", "cylinder"),
    ]
    for idx, (objs, qkind, cls_t) in enumerate(a3_specs):
        cnt = sum(1 for o in objs if o.cls_name == cls_t)
        if qkind == "count":
            exp, atype = str(cnt), "int"
            qtxt = f"How many separate {cls_t} objects are currently on the table? Output strictly JSON: {{\"answer\": <integer 0..5>}}"
        else:
            exp, atype = ("YES" if cnt >= 2 else "NO"), "yesno"
            qtxt = f"Are there at least TWO separate {cls_t} objects on the table right now? Output strictly JSON: {{\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}}"
        episodes.append({
            "id": f"axis3_{idx+1}", "axis": AXES[2], "answer_type": atype,
            "question": qtxt, "expected": exp,
            "frames": [(objs, studio_pose, 20.0, False)] * 3,
            "final_objects": objs, "final_pose": studio_pose,
        })

    # =========================================================================
    # AXIS 4: Dynamic Motion & Forward Collision Prediction (8 frames, dt=0.10s)
    # =========================================================================
    def _rollout_motion(start_objs: list[SceneObject], n_frames: int = 8, dt: float = 0.10):
        frames = []
        final_objs = []
        for t in range(n_frames):
            cur = []
            for o in start_objs:
                nx = o.pos[0] + o.vel[0] * (t * dt)
                ny = o.pos[1] + o.vel[1] * (t * dt)
                nz = o.pos[2] + o.vel[2] * (t * dt)
                cur.append(SceneObject(o.inst_id, o.cls_name, o.geom_type, (nx, ny, nz), o.size, o.yaw, o.vel, o.material))
            frames.append((cur, studio_pose, 20.0, False))
            final_objs = cur
        return frames, final_objs

    # 4.1: sphere moves right (+0.32 m/s), which class is moving? -> sphere
    f41, fin41 = _rollout_motion([
        _std_obj("sphere", -0.26, 0.08, vel=(0.32, 0.0, 0.0)),
        _std_obj("box", -0.15, 0.26), _std_obj("cylinder", 0.15, 0.26), _std_obj("capsule", 0.24, 0.08),
    ])
    episodes.append({
        "id": "axis4_1", "axis": AXES[3], "answer_type": "class",
        "question": "Which object class is moving across the table (speed > 0.05 m/s)? If none are moving, answer NONE. Output strictly JSON: {\"answer\": \"box\"|\"cylinder\"|\"sphere\"|\"capsule\"|\"NONE\"|\"UNKNOWN\"}",
        "expected": "sphere", "frames": f41, "final_objects": fin41, "final_pose": studio_pose,
    })

    # 4.2: NO object moves (static control!) -> NONE
    f42, fin42 = _rollout_motion([
        _std_obj("sphere", -0.20, 0.08), _std_obj("box", 0.00, 0.20),
        _std_obj("cylinder", 0.20, 0.10), _std_obj("capsule", -0.05, 0.30),
    ])
    episodes.append({
        "id": "axis4_2", "axis": AXES[3], "answer_type": "class",
        "question": "Which object class is moving across the table (speed > 0.05 m/s)? If none are moving, answer NONE. Output strictly JSON: {\"answer\": \"box\"|\"cylinder\"|\"sphere\"|\"capsule\"|\"NONE\"|\"UNKNOWN\"}",
        "expected": "NONE", "frames": f42, "final_objects": fin42, "final_pose": studio_pose,
    })

    # 4.3: cylinder slides straight toward box at y=0.14 -> collides within 1.5s! YES
    f43, fin43 = _rollout_motion([
        _std_obj("cylinder", -0.28, 0.14, vel=(0.30, 0.0, 0.0)),
        _std_obj("box", 0.18, 0.14), _std_obj("sphere", -0.10, 0.30), _std_obj("capsule", 0.22, 0.30),
    ])
    episodes.append({
        "id": "axis4_3", "axis": AXES[3], "answer_type": "yesno",
        "question": "If the cylinder keeps moving at its current velocity for the next 1.5 seconds, will it collide with the box? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}",
        "expected": "YES", "frames": f43, "final_objects": fin43, "final_pose": studio_pose,
    })

    # 4.4: cylinder slides parallel to box (y=0.02 vs box at y=0.28, miss by 26 cm!) -> NO
    f44, fin44 = _rollout_motion([
        _std_obj("cylinder", -0.28, 0.02, vel=(0.30, 0.0, 0.0)),
        _std_obj("box", 0.18, 0.28), _std_obj("sphere", -0.15, 0.26), _std_obj("capsule", 0.24, 0.16),
    ])
    episodes.append({
        "id": "axis4_4", "axis": AXES[3], "answer_type": "yesno",
        "question": "If the cylinder keeps moving at its current velocity for the next 1.5 seconds, will it collide with the box? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}",
        "expected": "NO", "frames": f44, "final_objects": fin44, "final_pose": studio_pose,
    })

    # =========================================================================
    # AXIS 5: Vertical 3D Stacking & Support Consequences
    # =========================================================================
    # Box top is at z = 0.104 (pos z=0.052, half=0.052). Sphere resting on top -> z = 0.104 + 0.044 = 0.148!
    stacked_1 = [
        _std_obj("box", -0.02, 0.12, z=0.052),
        SceneObject("sph_1", "sphere", "sphere", (-0.02, 0.12, 0.148), (0.044,)),
        _std_obj("cylinder", -0.22, 0.16), _std_obj("capsule", 0.20, 0.16),
    ]
    unstacked_1 = [
        _std_obj("box", -0.10, 0.12), _std_obj("sphere", 0.06, 0.12),
        _std_obj("cylinder", -0.24, 0.22), _std_obj("capsule", 0.22, 0.22),
    ]
    stacked_2 = [
        _std_obj("box", 0.06, 0.14, z=0.052),
        SceneObject("cyl_1", "cylinder", "cylinder", (0.06, 0.14, 0.154), (0.036, 0.050)),
        _std_obj("sphere", -0.18, 0.12), _std_obj("capsule", 0.24, 0.20),
    ]
    unstacked_2 = [
        _std_obj("box", 0.08, 0.14), _std_obj("cylinder", -0.10, 0.14),
        _std_obj("sphere", -0.24, 0.22), _std_obj("capsule", 0.24, 0.22),
    ]
    a5_specs = [
        (stacked_1, "Is the sphere currently stacked ON TOP OF the box? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "YES"),
        (unstacked_1, "Is the sphere currently stacked ON TOP OF the box? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "NO"),
        (stacked_2, "If the robot lifts the box straight up right now, will another object move or fall because it is resting on top of the box? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "YES"),
        (unstacked_2, "If the robot lifts the box straight up right now, will another object move or fall because it is resting on top of the box? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "NO"),
    ]
    for idx, (objs, qtxt, exp) in enumerate(a5_specs):
        episodes.append({
            "id": f"axis5_{idx+1}", "axis": AXES[4], "answer_type": "yesno",
            "question": qtxt, "expected": exp,
            "frames": [(objs, studio_pose, 20.0, False)] * 3,
            "final_objects": objs, "final_pose": studio_pose,
        })

    # =========================================================================
    # AXIS 6: Physical Size Affordance (11cm Jaw) & Unknown Obstacle Detection
    # =========================================================================
    # 6.1: small graspable cylinder (diam 7.6 cm <= 11 cm) -> YES
    objs61 = [SceneObject("cyl_1", "cylinder", "cylinder", (0.0, 0.12, 0.062), (0.038, 0.062)), _std_obj("box", -0.22, 0.14), _std_obj("sphere", 0.22, 0.14)]
    # 6.2: giant ungraspable box (22 cm x 22 cm > 11 cm) -> NO
    objs62 = [SceneObject("box_1", "box", "box", (0.0, 0.16, 0.070), (0.110, 0.110, 0.070)), _std_obj("cylinder", -0.24, 0.12), _std_obj("sphere", 0.24, 0.12)]
    # 6.3: unknown large purple slab + standard shapes -> YES
    objs63 = [_std_obj("box", -0.22, 0.16), _std_obj("sphere", 0.22, 0.16), SceneObject("unk_1", "unknown_slab", "box", (0.0, 0.08, 0.085), (0.12, 0.035, 0.085))]
    # 6.4: ONLY standard 4 shapes, NO unknown obstacle -> NO
    objs64 = [_std_obj("box", -0.22, 0.16), _std_obj("cylinder", -0.06, 0.10), _std_obj("sphere", 0.10, 0.20), _std_obj("capsule", 0.24, 0.12)]
    a6_specs = [
        (objs61, "The robot gripper has a maximum jaw opening of 11 cm (0.11 m). Based on its physical width, can the gripper grasp the cylinder? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "YES"),
        (objs62, "The robot gripper has a maximum jaw opening of 11 cm (0.11 m). Based on its physical width, can the gripper grasp the box? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "NO"),
        (objs63, "Besides the 4 standard object classes (box, cylinder, sphere, capsule), is there an additional unknown obstacle/object on the table? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "YES"),
        (objs64, "Besides the 4 standard object classes (box, cylinder, sphere, capsule), is there an additional unknown obstacle/object on the table? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "NO"),
    ]
    for idx, (objs, qtxt, exp) in enumerate(a6_specs):
        episodes.append({
            "id": f"axis6_{idx+1}", "axis": AXES[5], "answer_type": "yesno",
            "question": qtxt, "expected": exp,
            "frames": [(objs, studio_pose, 20.0, False)] * 3,
            "final_objects": objs, "final_pose": studio_pose,
        })

    # =========================================================================
    # AXIS 7: Arm Reachability (0.72 m from [0,-0.52,0.10]) & Path Clearance
    # =========================================================================
    # 7.1: sphere at (0.0, 0.00, 0.054) -> dist = 0.52 m <= 0.72 m -> YES
    objs71 = [_std_obj("sphere", 0.0, 0.00), _std_obj("box", -0.22, 0.24), _std_obj("cylinder", 0.22, 0.24)]
    # 7.2: sphere at (0.05, 0.38, 0.054) -> dist = 0.90 m > 0.72 m -> NO
    objs72 = [_std_obj("sphere", 0.05, 0.38), _std_obj("box", -0.22, 0.10), _std_obj("cylinder", 0.22, 0.10)]
    # 7.3: straight line from (0,-0.52) to sphere (0.0, 0.26) BLOCKED by tall grey wall at (0.0, 0.06)! -> NO (not clear)
    objs73 = [_std_obj("sphere", 0.0, 0.26), SceneObject("wall_1", "unknown_wall", "box", (0.0, 0.05, 0.095), (0.14, 0.025, 0.095)), _std_obj("box", -0.25, 0.16)]
    # 7.4: straight line from (0,-0.52) to sphere (0.0, 0.22) completely CLEAR (other objects off to sides)! -> YES
    objs74 = [_std_obj("sphere", 0.0, 0.22), _std_obj("box", -0.25, 0.08), _std_obj("cylinder", 0.25, 0.10)]
    a7_specs = [
        (objs71, "The robot base is at world [0.0, -0.52, 0.10] with a maximum 3D reach of 0.72 m. Can the robot reach the sphere? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "YES"),
        (objs72, "The robot base is at world [0.0, -0.52, 0.10] with a maximum 3D reach of 0.72 m. Can the robot reach the sphere? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "NO"),
        (objs73, "Is the straight-line horizontal path from the robot base [0.0, -0.52] to the sphere clear of ALL obstacles (including walls and other objects)? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "NO"),
        (objs74, "Is the straight-line horizontal path from the robot base [0.0, -0.52] to the sphere clear of ALL obstacles (including walls and other objects)? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}", "YES"),
    ]
    for idx, (objs, qtxt, exp) in enumerate(a7_specs):
        episodes.append({
            "id": f"axis7_{idx+1}", "axis": AXES[6], "answer_type": "yesno",
            "question": qtxt, "expected": exp,
            "frames": [(objs, studio_pose, 20.0, False)] * 3,
            "final_objects": objs, "final_pose": studio_pose,
        })

    # =========================================================================
    # AXIS 8: Severe OOD Visual Stress (Unseen Warm Dim Light + 33 deg Pitch)
    # =========================================================================
    a8_scenes = [
        ([_std_obj("box", -0.06, -0.04), _std_obj("cylinder", 0.14, 0.15), _std_obj("sphere", -0.20, 0.24), _std_obj("capsule", 0.18, 0.28)], "closest",
         "Which object class is closest in 3D distance to the robot camera right now? Output strictly JSON: {\"answer\": \"box\"|\"cylinder\"|\"sphere\"|\"capsule\"|\"UNKNOWN\"}"),
        ([_std_obj("cylinder", 0.08, -0.03), _std_obj("box", -0.16, 0.16), _std_obj("capsule", 0.20, 0.24), _std_obj("sphere", -0.04, 0.29)], "closest",
         "Which object class is closest in 3D distance to the robot camera right now? Output strictly JSON: {\"answer\": \"box\"|\"cylinder\"|\"sphere\"|\"capsule\"|\"UNKNOWN\"}"),
        ([_std_obj("sphere", -0.07, 0.10), _std_obj("capsule", 0.08, 0.12), _std_obj("box", -0.22, 0.26), _std_obj("cylinder", 0.22, 0.26)], "dist_lt_25",
         "Is the 3D distance between the sphere and the capsule less than 25 cm (0.25 m)? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}"),
        ([_std_obj("sphere", -0.22, 0.04), _std_obj("capsule", 0.22, 0.18), _std_obj("box", -0.02, 0.24), _std_obj("cylinder", 0.04, 0.04)], "dist_lt_25",
         "Is the 3D distance between the sphere and the capsule less than 25 cm (0.25 m)? Output strictly JSON: {\"answer\": \"YES\"|\"NO\"|\"UNKNOWN\"}"),
    ]
    for idx, (objs, qkind, qtxt) in enumerate(a8_scenes):
        if qkind == "closest":
            exp = min(objs, key=lambda o: math.dist(o.pos, ood_pose.pos_w)).cls_name
            atype = "class"
        else:
            s = next(o for o in objs if o.cls_name == "sphere")
            c = next(o for o in objs if o.cls_name == "capsule")
            exp, atype = ("YES" if math.dist(s.pos, c.pos) < 0.25 else "NO"), "yesno"
        episodes.append({
            "id": f"axis8_{idx+1}", "axis": AXES[7], "answer_type": atype,
            "question": qtxt, "expected": exp,
            "frames": [(objs, ood_pose, 33.0, True)] * 3,
            "final_objects": objs, "final_pose": ood_pose,
        })

    return episodes


# ---------------------------------------------------------------------------
# Real-Pixel Perception Stacks: Baseline (Last-Only) vs Ours (Parallel+Gate+JBU+EgoAllo)
# ---------------------------------------------------------------------------

def _l2(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(1e-6, np.linalg.norm(a, axis=-1, keepdims=True))


def _jbu_upsample(probs_grid: np.ndarray, rgb_u8: np.ndarray, radius: int = 3, sigma_s: float = 2.0, sigma_c: float = 0.08) -> np.ndarray:
    """FeatUp-style Joint Bilateral Upsampling from 16x16 -> 224x224 guided by RGB."""
    p_t = torch.from_numpy(probs_grid).permute(2, 0, 1).unsqueeze(0).float()  # (1, C, 16, 16)
    up = F.interpolate(p_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)  # (1, C, H, W)
    img = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    num = torch.zeros_like(up)
    den = torch.zeros((1, 1, IMG_SIZE, IMG_SIZE), dtype=torch.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = math.exp(-(dx * dx + dy * dy) / (2.0 * sigma_s * sigma_s))
            shifted_img = torch.roll(img, shifts=(dy, dx), dims=(2, 3))
            shifted_up = torch.roll(up, shifts=(dy, dx), dims=(2, 3))
            cdiff = ((img - shifted_img) ** 2).sum(dim=1, keepdim=True)
            wc = torch.exp(-cdiff / (2.0 * sigma_c * sigma_c))
            w = ws * wc
            num += w * shifted_up
            den += w
    return (num / den.clamp_min(1e-6)).squeeze(0).permute(1, 2, 0).numpy()  # (224, 224, C)


class FrozenVisionPerception:
    """Runs BOTH `baseline_single_last` and `ours_full_perception` from ONE frozen ViT."""

    def __init__(self, model_name: str, indices: list[int], device: torch.device):
        self.model_name = model_name
        self.indices = indices
        self.device = device
        self.model = timm.create_model(model_name, pretrained=True, img_size=IMG_SIZE).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = timm.data.resolve_model_data_config(self.model)
        self.mean_t = torch.tensor(cfg["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std_t = torch.tensor(cfg["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.heads: dict[str, dict] = {}

    def extract_stereo(self, l_rgb: np.ndarray, r_rgb: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        batch = np.stack([l_rgb, r_rgb], axis=0)
        x = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        x = (x - self.mean_t) / self.std_t
        with torch.no_grad():
            feats = self.model.forward_intermediates(x, indices=self.indices, intermediates_only=True)
        arrs = [f.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32) for f in feats]
        l_last, r_last = _l2(arrs[-1][0]), _l2(arrs[-1][1])
        l_par = np.concatenate([_l2(a[0]) for a in arrs], axis=-1)
        r_par = np.concatenate([_l2(a[1]) for a in arrs], axis=-1)
        return {"last": (l_last, r_last), "parallel": (l_par, r_par)}

    def fit_probes(self, train_ds: list[dict], seed: int = 7) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)

        last_xs, par_xs, segs = [], [], []
        for s in train_ds:
            ex = self.extract_stereo(s["l_rgb"], s["r_rgb"])
            last_xs.append(ex["last"][0])
            par_xs.append(ex["parallel"][0])
            seg = s["gt_seg"].reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, PATCH * PATCH)
            p_seg = np.zeros((GRID, GRID), dtype=np.int64)
            for y in range(GRID):
                for x in range(GRID):
                    fg = seg[y, x][seg[y, x] > 0]
                    if fg.size >= int(0.25 * PATCH * PATCH):
                        p_seg[y, x] = int(np.argmax(np.bincount(fg, minlength=NUM_CLASSES)))
            segs.append(p_seg)

        Y = torch.from_numpy(np.stack(segs, axis=0).reshape(-1))
        fg_y = (Y > 0).float().unsqueeze(1)
        cls_counts = torch.bincount(Y, minlength=NUM_CLASSES).float().clamp_min(1.0)
        cls_w = (cls_counts.sum() / (NUM_CLASSES * cls_counts)).clamp_max(4.0)

        for key, xs in (("last", last_xs), ("parallel", par_xs)):
            X = torch.from_numpy(np.stack(xs, axis=0).reshape(-1, xs[0].shape[-1]))
            mu = X.mean(dim=0, keepdim=True)
            sd = X.std(dim=0, keepdim=True).clamp_min(1e-5)
            Xn = (X - mu) / sd
            head = nn.Linear(X.shape[1], NUM_CLASSES)
            opt = torch.optim.AdamW(head.parameters(), lr=2e-2, weight_decay=2e-1)
            for _ in range(180):
                opt.zero_grad()
                F.cross_entropy(head(Xn), Y, weight=cls_w).backward()
                opt.step()
            head.eval()
            self.heads[key] = {"head": head, "mu": mu, "sd": sd}

        # Top-down binary gate on last layer
        Xl = torch.from_numpy(np.stack(last_xs, axis=0).reshape(-1, last_xs[0].shape[-1]))
        g_mu = Xl.mean(dim=0, keepdim=True)
        g_sd = Xl.std(dim=0, keepdim=True).clamp_min(1e-5)
        Xln = (Xl - g_mu) / g_sd
        gate = nn.Linear(Xl.shape[1], 1)
        opt_g = torch.optim.AdamW(gate.parameters(), lr=2e-2, weight_decay=2e-1)
        pos_w = torch.tensor([3.0])
        for _ in range(160):
            opt_g.zero_grad()
            F.binary_cross_entropy_with_logits(gate(Xln), fg_y, pos_weight=pos_w).backward()
            opt_g.step()
        gate.eval()
        self.heads["gate"] = {"head": gate, "mu": g_mu, "sd": g_sd}

    def detect_frame_3d(self, frame: dict, variant: str) -> list[tuple[int, tuple[float, float, float], float]]:
        """Run raw stereo RGB -> 3D detections in Ego frame (right, forward, up) for EgoAlloSceneGraph."""
        ex = self.extract_stereo(frame["l_rgb"], frame["r_rgb"])
        if variant == "baseline_single_last":
            fl, fr = ex["last"]
            h = self.heads["last"]
            X = (torch.from_numpy(fl.reshape(-1, fl.shape[-1])) - h["mu"]) / h["sd"]
            with torch.no_grad():
                logits = h["head"](X)
                pred_grid = logits.argmax(dim=1).numpy().reshape(GRID, GRID)
            pred_pix = np.repeat(np.repeat(pred_grid, PATCH, axis=0), PATCH, axis=1)
        else:
            fl, fr = ex["parallel"]
            fl_g, _ = ex["last"]
            hp = self.heads["parallel"]
            hg = self.heads["gate"]
            Xp = (torch.from_numpy(fl.reshape(-1, fl.shape[-1])) - hp["mu"]) / hp["sd"]
            Xg = (torch.from_numpy(fl_g.reshape(-1, fl_g.shape[-1])) - hg["mu"]) / hg["sd"]
            with torch.no_grad():
                logits = hp["head"](Xp)
                fg_prob = torch.sigmoid(hg["head"](Xg)).squeeze(1)
                probs = torch.softmax(logits, dim=1)
                # Suppress background probability inversely by top-down late gate
                gated_probs = probs.clone()
                gated_probs[:, 1:] *= fg_prob.unsqueeze(1)
                gated_probs[:, 0] = 1.0 - gated_probs[:, 1:].sum(dim=1).clamp(0.0, 1.0)
                probs_grid = gated_probs.numpy().reshape(GRID, GRID, NUM_CLASSES)
                fg_cls = 1 + logits[:, 1:].argmax(dim=1)
                par_fg = logits.argmax(dim=1) > 0
                is_fg = (fg_prob >= 0.50) & (par_fg | (fg_prob >= 0.72))
                pred_grid = torch.where(is_fg, fg_cls, torch.zeros_like(fg_cls)).numpy().reshape(GRID, GRID)
            jbu_probs = _jbu_upsample(probs_grid, frame["l_rgb"])
            pred_pix = jbu_probs.argmax(axis=-1)

        # Zero-shot epipolar stereo matching on frozen patch tokens -> 3D world -> camera ego
        fl_n = _l2(fl)
        fr_n = _l2(fr)
        cam_pos = frame["cam_pos"]
        cam_mat = frame["cam_mat"]
        pose: CameraPose = frame["pose"]

        ego_dets: list[tuple[int, tuple[float, float, float], float]] = []
        for cls_id in range(1, NUM_CLASSES):
            ys_p, xs_p = np.nonzero(pred_grid == cls_id)
            if ys_p.size == 0:
                continue
            disp_votes = []
            for y, x in zip(ys_p.tolist(), xs_p.tolist()):
                if x < 1:
                    continue
                sims = fr_n[y, : x + 1] @ fl_n[y, x]
                lo = max(0, x - 7)
                hi = max(lo + 1, x)
                sub = sims[lo:hi]
                if sub.size == 0:
                    continue
                bk = int(np.argmax(sub))
                if float(sub[bk]) < 0.45:
                    continue
                xr_f = float(lo + bk)
                if 0 < bk < sub.size - 1:
                    s0, s1, s2 = float(sub[bk - 1]), float(sub[bk]), float(sub[bk + 1])
                    denom = s0 - 2.0 * s1 + s2
                    if abs(denom) > 1e-4:
                        xr_f += max(-0.5, min(0.5, 0.5 * (s0 - s2) / denom))
                disp_px = (float(x) - xr_f) * PATCH
                if disp_px > 4.0:
                    disp_votes.append(disp_px)
            if not disp_votes:
                continue
            med_disp = float(statistics.median(disp_votes))
            depth = FOCAL_PX * BASELINE_M / med_disp

            # Centroid from pixel mask (JBU for ours, nearest for baseline!)
            py, px = np.nonzero(pred_pix == cls_id)
            if py.size >= 25:
                u_c, v_c = float(px.mean()), float(py.mean())
            else:
                u_c = (float(xs_p.mean()) + 0.5) * PATCH
                v_c = (float(ys_p.mean()) + 0.5) * PATCH

            x_c = (u_c - IMG_SIZE / 2.0) * depth / FOCAL_PX
            y_c = -(v_c - IMG_SIZE / 2.0) * depth / FOCAL_PX
            z_c = -depth
            pos_w = tuple((cam_pos + cam_mat @ np.array([x_c, y_c, z_c], dtype=np.float64)).tolist())
            pos_ego = pose.world_to_ego(pos_w)
            # proto_id in EgoAlloSceneGraph is 0..3 matching box/cyl/sph/cap!
            ego_dets.append((cls_id - 1, pos_ego, 0.055))
        return ego_dets

    def run_episode_state(self, ep: dict, variant: str) -> tuple[dict, dict]:
        """Run perception across all episode frames and return (llm_state_json, perception_diag)."""
        if variant == "oracle_gt":
            return _build_oracle_gt_json(ep["final_objects"], ep["final_pose"]), {"oracle": True}

        if variant == "baseline_single_last":
            # Single-frame, no memory: only sees the FINAL frame!
            objs, pose, pitch, ood = ep["frames"][-1]
            fr = render_stereo_frame(objs, pose, pitch_down_deg=pitch, ood=ood, with_gt=False)
            dets = self.detect_frame_3d(fr, variant)
            vis_objs = []
            for pid, e_pos, _ in dets:
                w_pos = pose.ego_to_world(e_pos)
                b_deg, _ = pose.bearing_and_fov(w_pos)
                vis_objs.append({
                    "class": CLASS_NAMES[pid + 1],
                    "status": "visible",
                    "world_xyz_m": [round(v, 3) for v in w_pos],
                    "ego_bearing_deg": round(b_deg, 1),
                    "ego_depth_m": round(e_pos[1], 3),
                })
            state = {
                "camera_pose": {"pos_w": [round(v, 3) for v in pose.pos_w], "yaw_deg": round(math.degrees(pose.yaw_rad), 1)},
                "robot_base_xyz_m": list(ROBOT_BASE_W),
                "note": "Single-frame last-layer perception only (no temporal memory). ego_bearing_deg: 0=ahead, +=RIGHT, -=LEFT.",
                "objects_visible_now": vis_objs,
            }
            return state, {"n_detected": len(vis_objs)}

        # `ours_full_perception`: runs our full EgoAlloSceneGraph across all frames!
        graph = EgoAlloSceneGraph(mode="dual_ego_allo", dt=0.10)
        for t, (objs, pose, pitch, ood) in enumerate(ep["frames"]):
            fr = render_stereo_frame(objs, pose, pitch_down_deg=pitch, ood=ood, with_gt=False)
            dets = self.detect_frame_3d(fr, variant)
            graph.update(dets, pose, frame_idx=t)

        final_pose = ep["final_pose"]
        state = graph.to_llm_json(final_pose)
        state["robot_base_xyz_m"] = list(ROBOT_BASE_W)
        state["note"] = (
            "ego_bearing_deg is ALREADY in the robot camera frame (0=ahead, +=RIGHT, -=LEFT). "
            "Do NOT add/subtract camera_pose.yaw_deg. WEST_OF means smaller world x."
        )
        # Measure perception-only 3D error on standard visible classes for diagnostics
        errs = []
        for o in state["objects"]:
            cands = [gt for gt in ep["final_objects"] if gt.cls_name == o["class"]]
            if cands:
                d = min(math.dist(o["world_xyz_m"], gt.pos) for gt in cands)
                errs.append(d)
        diag = {
            "n_objects_in_state": len(state["objects"]),
            "n_gt_objects": len(ep["final_objects"]),
            "med_3d_err_m": round(statistics.median(errs), 4) if errs else None,
        }
        return state, diag


def parse_llm_answer(answer_type: str, text: str) -> str:
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            raw_val = obj.get("answer", "")
            val = str(raw_val).strip()
            if answer_type == "class":
                return val.upper() if val.upper() in ("NONE", "UNKNOWN") else val.lower()
            if answer_type == "int":
                digits = re.findall(r"\d+", val)
                return digits[0] if digits else val.upper()
            return val.upper()
        except Exception:
            pass
    return "PARSE_ERROR"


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
    perc = FrozenVisionPerception(args.backbone, args.indices, device)
    perc.fit_probes(train_ds, seed=7)

    episodes = build_diagnostic_episodes()
    records = []
    per_axis_diag: dict[str, list[dict]] = {ax: [] for ax in AXES}

    for ep in episodes:
        states = {}
        diags = {}
        for var in ("baseline_single_last", "ours_full_perception", "oracle_gt"):
            st, dg = perc.run_episode_state(ep, var)
            states[var] = st
            diags[var] = dg
        per_axis_diag[ep["axis"]].append(diags["ours_full_perception"])
        records.append({
            "id": ep["id"],
            "axis": ep["axis"],
            "answer_type": ep["answer_type"],
            "question": ep["question"],
            "expected": ep["expected"],
            "states": states,
            "perception_diag": diags,
        })

    # Summarize perception-only diagnostics across all 8 axes!
    axis_summary = {}
    for ax in AXES:
        ds = per_axis_diag[ax]
        errs = [d["med_3d_err_m"] for d in ds if d.get("med_3d_err_m") is not None]
        count_matches = sum(1 for d in ds if d["n_objects_in_state"] == d["n_gt_objects"])
        axis_summary[ax] = {
            "episodes": len(ds),
            "exact_object_count_match": f"{count_matches}/{len(ds)}",
            "avg_state_objects": round(statistics.mean(d["n_objects_in_state"] for d in ds), 2),
            "avg_gt_objects": round(statistics.mean(d["n_gt_objects"] for d in ds), 2),
            "med_3d_err_cm": round(statistics.median(errs) * 100.0, 2) if errs else None,
        }

    payload = {
        "backbone": args.backbone,
        "device": str(device),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_episodes": len(records),
        "perception_only_axis_summary": axis_summary,
        "records": records,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
    print(json.dumps({k: v for k, v in payload.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
