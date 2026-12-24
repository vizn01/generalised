"""P01: Parallel specialist extraction vs serial cascade for semantic-spatial perception.

Compares three architectural paradigms on paired synthetic stereo scenes:
  1. flat_centroid: P00-style whole-object visible color centroid.
  2. serial_s{1,2,4}: strictly sequential stages (raw RGB -> discrete label map
     at stride S -> geometry/boundaries from label map -> object percept).
     Raw RGB is discarded after Stage 1 so early loss compounds downstream.
  3. parallel_convergent: independent specialists (surface/color, edge/corner
     geometry, local texture/part pattern, boundary ownership) all read directly
     from full-resolution raw RGB and converge into a single ObjectPercept.

Also runs single-specialist ablations (parallel_no_boundary, parallel_no_parts)
to measure each specialist's independent contribution.

Requires numpy (and optional PIL for --save-figure). Leaves P00 (perception/stereo.py)
completely untouched.

Estimator invariant: every estimator receives only RGB uint8 arrays (H, W, 3),
fixed camera calibration, and the known prototype bank. Simulator object centers,
true occlusion flags, and ground-truth masks are used strictly for scoring.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass

import numpy as np

# Exact same FOV as P00 (160x120, f=130) at 2x resolution so internal 2x2 part
# patterns and edges are cleanly observable.
WIDTH, HEIGHT = 320, 240
FOCAL_PX = 260.0
BG_COLOR = np.array([18.0, 20.0, 24.0], dtype=np.float32)

LAYOUTS = (
    "separated_clean",
    "occlusion_clean",
    "occlusion_noisy",
    "repeated_color_occluded",
)

VARIANTS = (
    "flat_centroid",
    "serial_s1",
    "serial_s2",
    "serial_s4",
    "parallel_no_boundary",
    "parallel_no_parts",
    "parallel_convergent",
)


@dataclass(frozen=True)
class Prototype:
    proto_id: int
    name: str
    base_rgb: tuple[int, int, int]
    # 2x2 internal luminance offsets ordered (tl, tr, bl, br)
    quad_offsets: tuple[float, float, float, float]
    pattern_kind: str  # "diag" or "band"


DISTINCT_PROTOTYPES = (
    Prototype(0, "coral_diag", (225, 82, 68), (28.0, -24.0, -24.0, 28.0), "diag"),
    Prototype(1, "mint_band", (58, 198, 104), (28.0, 28.0, -26.0, -26.0), "band"),
)

REPEATED_COLOR_PROTOTYPES = (
    Prototype(0, "shared_diag", (215, 118, 76), (30.0, -26.0, -26.0, 30.0), "diag"),
    Prototype(1, "shared_band", (215, 118, 76), (30.0, 30.0, -26.0, -26.0), "band"),
)


@dataclass(frozen=True)
class SceneObject:
    proto: Prototype
    center: tuple[float, float, float]
    size: float


@dataclass(frozen=True)
class Anchor:
    u: float
    v: float
    kind: str  # e.g. "corner_tl", "edge_left", "part_center", "centroid"
    weight: float = 1.0


@dataclass(frozen=True)
class ObjectPercept:
    """Single convergent perception combining semantic & spatial cues."""

    proto_id: int
    identity_confidence: float
    anchors: tuple[Anchor, ...]
    center_uv: tuple[float, float] | None
    est_side_px: float | None
    free_sides: tuple[str, ...]
    occluded_sides: tuple[str, ...]
    is_occluded: bool
    cue_agreement: float
    source: str


@dataclass(frozen=True)
class RenderGroundTruth:
    """Scoring-only ground truth returned by the simulator."""

    proto_id: int
    center: tuple[float, float, float]
    size: float
    # Exact projected corners: (tl, tr, br, bl)
    corners_uv: tuple[tuple[float, float], ...]
    visible_pixels: int
    full_pixels: int
    visible_fraction: float
    is_occluded: bool
    visible_mask: np.ndarray  # (H, W) bool


# ---------------------------------------------------------------------------
# Simulator (paired RNG across layouts)
# ---------------------------------------------------------------------------

def _project_bounds(obj: SceneObject, camera_x: float) -> tuple[float, float, float, float, int, int, int, int]:
    x, y, z = obj.center
    u = WIDTH / 2.0 + FOCAL_PX * (x - camera_x) / z
    v = HEIGHT / 2.0 + FOCAL_PX * y / z
    radius = FOCAL_PX * obj.size / (2.0 * z)
    u0, u1 = u - radius, u + radius
    v0, v1 = v - radius, v + radius
    left = max(0, math.ceil(u0 - 0.5))
    right = min(WIDTH, math.ceil(u1 - 0.5))
    top = max(0, math.ceil(v0 - 0.5))
    bottom = min(HEIGHT, math.ceil(v1 - 0.5))
    return u0, v0, u1, v1, left, top, right, bottom


def _paint_object_patch(obj: SceneObject, u0: float, v0: float, u1: float, v1: float, left: int, top: int, right: int, bottom: int) -> np.ndarray:
    """Render an object's base RGB + 2x2 internal pattern over its clipped pixel box."""
    xs = np.arange(left, right, dtype=np.float32) + 0.5
    ys = np.arange(top, bottom, dtype=np.float32) + 0.5
    u_mid = 0.5 * (u0 + u1)
    v_mid = 0.5 * (v0 + v1)
    is_right = xs[None, :] >= u_mid
    is_bottom = ys[:, None] >= v_mid
    tl, tr, bl, br = obj.proto.quad_offsets
    offset = np.where(
        is_bottom,
        np.where(is_right, br, bl),
        np.where(is_right, tr, tl),
    ).astype(np.float32)
    base = np.array(obj.proto.base_rgb, dtype=np.float32)[None, None, :]
    return np.clip(base + offset[:, :, None], 0.0, 255.0)


def render(
    scene: tuple[SceneObject, ...],
    camera_x: float,
    noise_std: float = 0.0,
    noise_seed: int | None = None,
) -> tuple[np.ndarray, dict[int, RenderGroundTruth]]:
    """Render scene far-to-near. Returns (rgb_uint8, gt_by_role_idx).

    gt_by_role_idx is keyed by the object's index in `scene` (0=near, 1=far) and
    is strictly for scoring — never passed to estimators.
    """
    canvas = np.broadcast_to(BG_COLOR, (HEIGHT, WIDTH, 3)).copy()
    owner = np.full((HEIGHT, WIDTH), -1, dtype=np.int16)

    order = sorted(range(len(scene)), key=lambda i: scene[i].center[2], reverse=True)
    bounds_by_idx: dict[int, tuple] = {}
    full_pixels_by_idx: dict[int, int] = {}

    for idx in order:
        obj = scene[idx]
        bounds = _project_bounds(obj, camera_x)
        bounds_by_idx[idx] = bounds
        u0, v0, u1, v1, left, top, right, bottom = bounds
        full_pixels_by_idx[idx] = max(0, right - left) * max(0, bottom - top)
        if right <= left or bottom <= top:
            continue
        canvas[top:bottom, left:right] = _paint_object_patch(obj, u0, v0, u1, v1, left, top, right, bottom)
        owner[top:bottom, left:right] = idx

    if noise_std > 0.0:
        n_rng = np.random.default_rng(noise_seed)
        canvas = canvas + n_rng.normal(0.0, noise_std, size=canvas.shape).astype(np.float32)

    rgb = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)

    gt: dict[int, RenderGroundTruth] = {}
    for idx, obj in enumerate(scene):
        u0, v0, u1, v1, *_ = bounds_by_idx[idx]
        mask = owner == idx
        vis = int(mask.sum())
        full = full_pixels_by_idx[idx]
        frac = (vis / full) if full > 0 else 0.0
        gt[idx] = RenderGroundTruth(
            proto_id=obj.proto.proto_id,
            center=obj.center,
            size=obj.size,
            corners_uv=((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
            visible_pixels=vis,
            full_pixels=full,
            visible_fraction=frac,
            is_occluded=(vis < full),
            visible_mask=mask,
        )
    return rgb, gt


def make_scene(rng: random.Random, layout: str) -> tuple[tuple[SceneObject, SceneObject], tuple[Prototype, ...], float]:
    """Generate paired scenes using the exact same RNG draw order across layouts."""
    near_x = rng.uniform(-0.08, 0.05)
    near_y = rng.uniform(-0.08, 0.08)
    near_z = rng.uniform(0.75, 1.25)
    far_z = rng.uniform(1.35, 2.1)
    far_x = rng.uniform(0.25, 0.38)
    far_y = rng.uniform(-0.09, 0.09)
    overlap_x = rng.uniform(-0.08, 0.12)
    overlap_y = rng.uniform(-0.08, 0.08)
    proto_order = rng.sample((0, 1), k=2)

    if layout != "separated_clean":
        far_x = near_x * far_z / near_z + overlap_x
        far_y = near_y * far_z / near_z + overlap_y

    if layout == "repeated_color_occluded":
        prototypes = REPEATED_COLOR_PROTOTYPES
        noise_std = 8.0
    elif layout == "occlusion_noisy":
        prototypes = DISTINCT_PROTOTYPES
        noise_std = 12.0
    else:
        prototypes = DISTINCT_PROTOTYPES
        noise_std = 0.0

    near_obj = SceneObject(prototypes[proto_order[0]], (near_x, near_y, near_z), 0.13)
    far_obj = SceneObject(prototypes[proto_order[1]], (far_x, far_y, far_z), 0.19)
    return (near_obj, far_obj), prototypes, noise_std


# ---------------------------------------------------------------------------
# Shared image helpers (read only RGB arrays)
# ---------------------------------------------------------------------------

def _box_mean_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast integral-image box mean with edge-replicated padding."""
    h, w = arr.shape
    padded = np.pad(arr, radius, mode="edge")
    # 2D prefix sum with leading row/col of zeros
    cs = np.zeros((h + 2 * radius + 1, w + 2 * radius + 1), dtype=np.float64)
    cs[1:, 1:] = np.cumsum(np.cumsum(padded.astype(np.float64), axis=0), axis=1)
    k = 2 * radius + 1
    total = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return (total / (k * k)).astype(np.float32)


def _connected_components(mask: np.ndarray, min_pixels: int = 24) -> list[np.ndarray]:
    """4-connected components on a small binary mask."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comps: list[np.ndarray] = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        pixels = []
        while stack:
            cy, cx = stack.pop()
            pixels.append((cy, cx))
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
        if len(pixels) >= min_pixels:
            comp = np.zeros((h, w), dtype=bool)
            py, px = zip(*pixels)
            comp[list(py), list(px)] = True
            comps.append(comp)
    return comps


def _rgb_distance(rgb: np.ndarray, color: np.ndarray) -> np.ndarray:
    diff = rgb - color[None, None, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def _unique_color_groups(prototypes: tuple[Prototype, ...]) -> list[tuple[np.ndarray, list[int]]]:
    groups: dict[tuple[int, int, int], list[int]] = {}
    for p in prototypes:
        groups.setdefault(p.base_rgb, []).append(p.proto_id)
    return [(np.array(c, dtype=np.float32), ids) for c, ids in groups.items()]


def _side_coordinates(
    comp: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return outer pixel-edge coordinates (left, top, right, bottom) of a mask."""
    ys, xs = np.nonzero(comp)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _infer_center_and_anchors(
    left: float,
    top: float,
    right: float,
    bottom: float,
    free_sides: tuple[str, ...],
    part_center: tuple[float, float] | None,
    use_boundary: bool,
    use_parts: bool,
    centroid_uv: tuple[float, float],
) -> tuple[tuple[float, float], float | None, tuple[Anchor, ...]]:
    """Construct physical anchors and center estimate strictly from visible cues."""
    anchors: list[Anchor] = []
    width = max(1.0, right - left)
    height = max(1.0, bottom - top)

    free_set = set(free_sides) if use_boundary else {"left", "right", "top", "bottom"}
    has_h = "left" in free_set and "right" in free_set
    has_v = "top" in free_set and "bottom" in free_set

    # Estimate true square side length strictly from unoccluded opposite edges.
    if has_h and has_v:
        est_side = 0.5 * (width + height)
    elif has_v:
        est_side = height
    elif has_h:
        est_side = width
    else:
        est_side = None

    # Add free edge & corner anchors (physical points that stay aligned across views).
    if "left" in free_set:
        anchors.append(Anchor(left, 0.5 * (top + bottom), "edge_left", 1.0))
    if "right" in free_set:
        anchors.append(Anchor(right, 0.5 * (top + bottom), "edge_right", 1.0))
    if "top" in free_set:
        anchors.append(Anchor(0.5 * (left + right), top, "edge_top", 1.0))
    if "bottom" in free_set:
        anchors.append(Anchor(0.5 * (left + right), bottom, "edge_bottom", 1.0))

    if "top" in free_set and "left" in free_set:
        anchors.append(Anchor(left, top, "corner_tl", 1.5))
    if "top" in free_set and "right" in free_set:
        anchors.append(Anchor(right, top, "corner_tr", 1.5))
    if "bottom" in free_set and "left" in free_set:
        anchors.append(Anchor(left, bottom, "corner_bl", 1.5))
    if "bottom" in free_set and "right" in free_set:
        anchors.append(Anchor(right, bottom, "corner_br", 1.5))

    # Add part center anchor if consistent with any free opposite-edge pair!
    # (Prevents a stray border/noise peak from overriding unoccluded geometry.)
    trusted_part: tuple[float, float] | None = None
    if use_parts and part_center is not None:
        px, py = part_center
        x_ok = (not has_h) or abs(px - 0.5 * (left + right)) <= 2.5
        y_ok = (not has_v) or abs(py - 0.5 * (top + bottom)) <= 2.5
        if x_ok and y_ok:
            trusted_part = (px, py)
            anchors.append(Anchor(px, py, "part_center", 2.5))

    # Derive unified center estimate by CONVERGING free-edge geometry and trusted parts:
    # - When opposite edges are free, averaging two subpixel edges cancels quantization.
    # - When one or both sides on an axis are occluded, the trusted internal part anchor
    #   or free-edge + unoccluded side length preserves the true physical center!
    if has_h:
        cx_geom = 0.5 * (left + right)
        cx = cx_geom if trusted_part is None else (0.7 * cx_geom + 0.3 * trusted_part[0])
    elif trusted_part is not None:
        cx = trusted_part[0]
    elif "left" in free_set and est_side is not None:
        cx = left + 0.5 * est_side
    elif "right" in free_set and est_side is not None:
        cx = right - 0.5 * est_side
    else:
        cx = centroid_uv[0]

    if has_v:
        cy_geom = 0.5 * (top + bottom)
        cy = cy_geom if trusted_part is None else (0.7 * cy_geom + 0.3 * trusted_part[1])
    elif trusted_part is not None:
        cy = trusted_part[1]
    elif "top" in free_set and est_side is not None:
        cy = top + 0.5 * est_side
    elif "bottom" in free_set and est_side is not None:
        cy = bottom - 0.5 * est_side
    else:
        cy = centroid_uv[1]

    # When we know the unoccluded side and at least one free edge on each axis,
    # synthesize an object_center anchor derived from those physical edges.
    if use_boundary and est_side is not None and (("left" in free_set) or ("right" in free_set)) and (("top" in free_set) or ("bottom" in free_set)):
        anchors.append(Anchor(cx, cy, "geom_center", 2.0))
    else:
        anchors.append(Anchor(centroid_uv[0], centroid_uv[1], "centroid", 0.5))

    return (cx, cy), est_side, tuple(anchors)


# ---------------------------------------------------------------------------
# Variant 1: Flat pooled centroid (P00-style baseline)
# ---------------------------------------------------------------------------

def extract_flat_centroid(rgb_u8: np.ndarray, prototypes: tuple[Prototype, ...]) -> list[ObjectPercept]:
    rgb = rgb_u8.astype(np.float32)
    groups = _unique_color_groups(prototypes)
    percepts: list[ObjectPercept] = []

    bg_dist = _rgb_distance(rgb, BG_COLOR)
    dists = np.stack([_rgb_distance(rgb, c) for c, _ in groups], axis=0)
    nearest_g = np.argmin(dists, axis=0)
    min_d = np.min(dists, axis=0)
    fg = (bg_dist > 35.0) & (min_d < 90.0)

    for g_idx, (_, ids) in enumerate(groups):
        mask = fg & (nearest_g == g_idx)
        for comp in _connected_components(mask, min_pixels=24):
            ys, xs = np.nonzero(comp)
            cx = float(xs.mean() + 0.5)
            cy = float(ys.mean() + 0.5)
            # Without internal pattern extraction, repeated color defaults to first proto.
            proto_id = ids[0]
            conf = 1.0 if len(ids) == 1 else 0.5
            percepts.append(
                ObjectPercept(
                    proto_id=proto_id,
                    identity_confidence=conf,
                    anchors=(Anchor(cx, cy, "centroid", 1.0),),
                    center_uv=(cx, cy),
                    est_side_px=None,
                    free_sides=("left", "right", "top", "bottom"),
                    occluded_sides=(),
                    is_occluded=False,
                    cue_agreement=conf,
                    source="flat_centroid",
                )
            )
    return percepts


# ---------------------------------------------------------------------------
# Variant 2: Serial cascade (raw RGB discarded after Stage 1)
# ---------------------------------------------------------------------------

def _serial_stage1_labels(rgb_u8: np.ndarray, prototypes: tuple[Prototype, ...], stride: int) -> np.ndarray:
    """Stage 1: compress raw RGB into a discrete semantic label map at stride S.

    Raw RGB is discarded after this stage.
    """
    rgb = rgb_u8.astype(np.float32)
    h, w, _ = rgb.shape
    if stride > 1:
        hs, ws = h // stride, w // stride
        rgb_s = rgb[: hs * stride, : ws * stride].reshape(hs, stride, ws, stride, 3).mean(axis=(1, 3))
    else:
        rgb_s = rgb

    groups = _unique_color_groups(prototypes)
    bg_dist = _rgb_distance(rgb_s, BG_COLOR)
    dists = np.stack([_rgb_distance(rgb_s, c) for c, _ in groups], axis=0)
    nearest_g = np.argmin(dists, axis=0)
    min_d = np.min(dists, axis=0)

    labels = np.zeros(rgb_s.shape[:2], dtype=np.int16)  # 0=background, 1..G=color group
    fg = (bg_dist > 35.0) & (min_d < 90.0)
    labels[fg] = nearest_g[fg] + 1
    return labels


def _serial_stage2_geometry_and_boundaries(labels: np.ndarray, stride: int) -> list[dict]:
    """Stage 2: extract components, sides, and free/occluded borders ONLY from Stage-1 labels."""
    min_px = max(4, 24 // (stride * stride))
    records: list[dict] = []
    for g_val in np.unique(labels):
        if g_val == 0:
            continue
        for comp in _connected_components(labels == g_val, min_pixels=min_px):
            ys, xs = np.nonzero(comp)
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            h, w = labels.shape

            # Check side borders strictly in label space.
            def _side_is_occluded(side: str) -> bool:
                if side == "left":
                    if x0 == 0:
                        return True
                    edge_ys = ys[xs == x0]
                    neighbors = labels[edge_ys, x0 - 1]
                elif side == "right":
                    if x1 + 1 >= w:
                        return True
                    edge_ys = ys[xs == x1]
                    neighbors = labels[edge_ys, x1 + 1]
                elif side == "top":
                    if y0 == 0:
                        return True
                    edge_xs = xs[ys == y0]
                    neighbors = labels[y0 - 1, edge_xs]
                else:
                    if y1 + 1 >= h:
                        return True
                    edge_xs = xs[ys == y1]
                    neighbors = labels[y1 + 1, edge_xs]
                if neighbors.size == 0:
                    return True
                other_obj = (neighbors != 0) & (neighbors != g_val)
                return float(other_obj.mean()) > 0.15

            free_sides = []
            occ_sides = []
            for side in ("left", "right", "top", "bottom"):
                if _side_is_occluded(side):
                    occ_sides.append(side)
                else:
                    free_sides.append(side)

            # Coordinates quantized to stride S grid — irreversible spatial loss!
            records.append(
                {
                    "group_idx": int(g_val - 1),
                    "left": float(x0 * stride),
                    "top": float(y0 * stride),
                    "right": float((x1 + 1) * stride),
                    "bottom": float((y1 + 1) * stride),
                    "centroid_uv": (float((xs.mean() + 0.5) * stride), float((ys.mean() + 0.5) * stride)),
                    "free_sides": tuple(free_sides),
                    "occluded_sides": tuple(occ_sides),
                    "area_px": int(comp.sum()) * stride * stride,
                }
            )
    return records


def extract_serial(rgb_u8: np.ndarray, prototypes: tuple[Prototype, ...], stride: int = 1) -> list[ObjectPercept]:
    """Strictly sequential cascade: Stage 1 -> Stage 2 -> Stage 3 ObjectPercept."""
    groups = _unique_color_groups(prototypes)
    labels = _serial_stage1_labels(rgb_u8, prototypes, stride=stride)
    geom_records = _serial_stage2_geometry_and_boundaries(labels, stride=stride)

    percepts: list[ObjectPercept] = []
    for rec in geom_records:
        ids = groups[rec["group_idx"]][1]
        # Internal pattern was lost in Stage 1 discrete labeling — cannot recover!
        proto_id = ids[0]
        conf = 1.0 if len(ids) == 1 else 0.5
        center_uv, est_side, anchors = _infer_center_and_anchors(
            rec["left"],
            rec["top"],
            rec["right"],
            rec["bottom"],
            rec["free_sides"],
            part_center=None,
            use_boundary=True,
            use_parts=False,
            centroid_uv=rec["centroid_uv"],
        )
        percepts.append(
            ObjectPercept(
                proto_id=proto_id,
                identity_confidence=conf,
                anchors=anchors,
                center_uv=center_uv,
                est_side_px=est_side,
                free_sides=rec["free_sides"],
                occluded_sides=rec["occluded_sides"],
                is_occluded=len(rec["occluded_sides"]) > 0,
                cue_agreement=0.5 * conf,
                source=f"serial_s{stride}",
            )
        )
    return percepts


# ---------------------------------------------------------------------------
# Variant 3: Parallel specialists -> convergent ObjectPercept
# ---------------------------------------------------------------------------

def _specialist_surface(rgb: np.ndarray, prototypes: tuple[Prototype, ...]) -> dict:
    """Specialist 1 (raw RGB): color/surface membership & foreground support."""
    groups = _unique_color_groups(prototypes)
    bg_dist = _rgb_distance(rgb, BG_COLOR)
    dists = np.stack([_rgb_distance(rgb, c) for c, _ in groups], axis=0)
    nearest_g = np.argmin(dists, axis=0)
    min_d = np.min(dists, axis=0)
    # Mild spatial consistency only on membership vote keeps edges crisp.
    fg_prob = np.clip((bg_dist - 25.0) / 35.0, 0.0, 1.0)
    fg = (bg_dist > 35.0) & (min_d < 95.0)
    return {
        "groups": groups,
        "nearest_g": nearest_g,
        "fg": fg,
        "fg_prob": fg_prob,
    }


def _specialist_edges_subpixel(rgb: np.ndarray) -> dict:
    """Specialist 2 (raw RGB): fine directional edge & gradient magnitudes."""
    # Max channel gradient preserves edges even across isoluminant color transitions.
    gx = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    gy = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    diff_x = rgb[:, 1:, :] - rgb[:, :-1, :]
    diff_y = rgb[1:, :, :] - rgb[:-1, :, :]
    gx[:, :-1] = np.sqrt(np.sum(diff_x * diff_x, axis=2))
    gy[:-1, :] = np.sqrt(np.sum(diff_y * diff_y, axis=2))
    # Signed luminance step maps for internal 2x2 pattern alignment.
    luma = _luma(rgb)
    lgx = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    lgy = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    lgx[:, :-1] = luma[:, 1:] - luma[:, :-1]
    lgy[:-1, :] = luma[1:, :] - luma[:-1, :]
    return {"gx": gx, "gy": gy, "lgx": lgx, "lgy": lgy, "luma": luma}


def _specialist_parts_texture(rgb: np.ndarray, prototypes: tuple[Prototype, ...]) -> dict:
    """Specialist 3 (raw RGB): internal 2x2 part-junction detector & identity cue.

    Reads raw luminance directly (no color-class bottleneck!), so it works even
    when two objects share identical base color or when one side is occluded.
    """
    luma = _luma(rgb)
    # 2x2 high-pass residual computed with a tight local mean (keeps internal steps crisp).
    # For clean cross/band detection we integrate signed contrast over a small radius r.
    r = 4
    h, w = luma.shape
    padded = np.pad(luma, r, mode="edge")
    cs = np.zeros((h + 2 * r + 1, w + 2 * r + 1), dtype=np.float64)
    cs[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)

    def _rect_sum(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        return cs[y1 : y1 + h, x1 : x1 + w] - cs[y0 : y0 + h, x1 : x1 + w] - cs[y1 : y1 + h, x0 : x0 + w] + cs[y0 : y0 + h, x0 : x0 + w]

    # Exact quadrant sums around every pixel boundary (between pixel x-1 and x, y-1 and y).
    # Note: shifting coordinates by 0.5 aligns the template directly onto pixel seams!
    tl = _rect_sum(0, r, 0, r) / (r * r)
    tr = _rect_sum(0, r, r, 2 * r) / (r * r)
    bl = _rect_sum(r, 2 * r, 0, r) / (r * r)
    br = _rect_sum(r, 2 * r, r, 2 * r) / (r * r)

    # Response maps for each prototype's internal 2x2 pattern (positive = match).
    # Also compute a local variance/contrast normalization to reject background edges.
    responses: dict[int, np.ndarray] = {}
    for p in prototypes:
        ptl, ptr, pbl, pbr = p.quad_offsets
        norm_p = math.sqrt(ptl * ptl + ptr * ptr + pbl * pbl + pbr * pbr)
        # Signed inner product with quadrant contrast around their local mean.
        qmean = 0.25 * (tl + tr + bl + br)
        dtl, dtr, dbl, dbr = tl - qmean, tr - qmean, bl - qmean, br - qmean
        score = (dtl * ptl + dtr * ptr + dbl * pbl + dbr * pbr) / (norm_p + 1e-6)
        responses[p.proto_id] = score.astype(np.float32)

    # Horizontal seam map for "band" pattern (top half brighter than bottom half).
    top_mean = 0.5 * (tl + tr)
    bot_mean = 0.5 * (bl + br)
    h_band_score = (top_mean - bot_mean).astype(np.float32)
    # Vertical seam map for "diag" pattern (left/right sign flip).
    diag_cross = (0.5 * (tl + br) - 0.5 * (tr + bl)).astype(np.float32)

    # Interior-safe indicator: all 4 quadrants must be clearly non-background
    # AND share uniform chromaticity (rejects occlusion borders where a window
    # straddles two objects with different base colors!).
    bg_luma = float(0.299 * BG_COLOR[0] + 0.587 * BG_COLOR[1] + 0.114 * BG_COLOR[2])
    interior = (tl > bg_luma + 30.0) & (tr > bg_luma + 30.0) & (bl > bg_luma + 30.0) & (br > bg_luma + 30.0)

    # Compute per-channel quadrant means for chromaticity check (zero-leak RGB).
    rg_diff = rgb[:, :, 0] - rgb[:, :, 1]
    rb_diff = rgb[:, :, 0] - rgb[:, :, 2]

    def _quad_spread(ch: np.ndarray) -> np.ndarray:
        p_ch = np.pad(ch, r, mode="edge")
        c_ch = np.zeros((h + 2 * r + 1, w + 2 * r + 1), dtype=np.float64)
        c_ch[1:, 1:] = np.cumsum(np.cumsum(p_ch, axis=0), axis=1)

        def _qmean(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
            return (c_ch[y1 : y1 + h, x1 : x1 + w] - c_ch[y0 : y0 + h, x1 : x1 + w] - c_ch[y1 : y1 + h, x0 : x0 + w] + c_ch[y0 : y0 + h, x0 : x0 + w]) / (r * r)

        q0, q1, q2, q3 = _qmean(0, r, 0, r), _qmean(0, r, r, 2 * r), _qmean(r, 2 * r, 0, r), _qmean(r, 2 * r, r, 2 * r)
        qmax = np.maximum(np.maximum(q0, q1), np.maximum(q2, q3))
        qmin = np.minimum(np.minimum(q0, q1), np.minimum(q2, q3))
        return (qmax - qmin).astype(np.float32)

    uniform_chroma = (_quad_spread(rg_diff) < 28.0) & (_quad_spread(rb_diff) < 28.0)
    interior = interior & uniform_chroma

    # Explicit 4-quadrant sign consistency gates reject partial border leaks.
    qmean = 0.25 * (tl + tr + bl + br)
    dtl, dtr, dbl, dbr = tl - qmean, tr - qmean, bl - qmean, br - qmean
    diag_sign_ok = (dtl > 8.0) & (dbr > 8.0) & (dtr < -8.0) & (dbl < -8.0)
    band_sign_ok = (dtl > 8.0) & (dtr > 8.0) & (dbl < -8.0) & (dbr < -8.0)
    for p in prototypes:
        if p.pattern_kind == "diag":
            responses[p.proto_id] = np.where(diag_sign_ok, responses[p.proto_id], -50.0).astype(np.float32)
        else:
            responses[p.proto_id] = np.where(band_sign_ok, responses[p.proto_id], -50.0).astype(np.float32)

    return {
        "responses": responses,
        "diag_cross": diag_cross,
        "h_band_score": h_band_score,
        "interior": interior,
        "uniform_chroma": uniform_chroma,
        "quad_means": (tl.astype(np.float32), tr.astype(np.float32), bl.astype(np.float32), br.astype(np.float32)),
        "radius": r,
    }


def _specialist_boundary_ownership(rgb: np.ndarray, comp: np.ndarray) -> dict:
    """Specialist 4 (raw RGB): classify each side of a region as FREE vs OCCLUDED.

    Inspects raw RGB contrast outside each border directly — separating true
    background-adjacent self-edges from object-adjacent occlusion boundaries.
    """
    ys, xs = np.nonzero(comp)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bg_dist = _rgb_distance(rgb, BG_COLOR)

    def _check_side(side: str) -> tuple[bool, float]:
        # Sample just outside the component boundary (2 px step handles mild noise).
        if side == "left":
            if x0 <= 0:
                return True, 0.0
            edge_ys = ys[xs == x0]
            outside_d = bg_dist[edge_ys, max(0, x0 - 2)]
        elif side == "right":
            if x1 + 1 >= WIDTH:
                return True, 0.0
            edge_ys = ys[xs == x1]
            outside_d = bg_dist[edge_ys, min(WIDTH - 1, x1 + 2)]
        elif side == "top":
            if y0 <= 0:
                return True, 0.0
            edge_xs = xs[ys == y0]
            outside_d = bg_dist[max(0, y0 - 2), edge_xs]
        else:
            if y1 + 1 >= HEIGHT:
                return True, 0.0
            edge_xs = xs[ys == y1]
            outside_d = bg_dist[min(HEIGHT - 1, y1 + 2), edge_xs]
        if outside_d.size == 0:
            return True, 0.0
        # Background pixels have small distance to BG_COLOR; occluders are far from BG.
        occ_frac = float((outside_d > 42.0).mean())
        return occ_frac > 0.12, 1.0 - occ_frac

    # True border ownership: distinguish a convex/intact OCCLUDER touching another
    # object from an OCCLUDED object whose side is clipped or notched.
    # For a touching side, check whether the side has a concavity/notch (low fill ratio
    # along the box or a cropped aspect ratio) — zero ground truth, pure RGB geometry!
    box_w = float(x1 - x0 + 1)
    box_h = float(y1 - y0 + 1)
    fill_ratio = float(comp.sum()) / max(1.0, box_w * box_h)

    touching_sides = []
    free_sides = []
    conf_sum = 0.0
    for side in ("left", "right", "top", "bottom"):
        is_touch, side_free_frac = _check_side(side)
        if is_touch:
            touching_sides.append(side)
            conf_sum += 1.0 - side_free_frac
        else:
            free_sides.append(side)
            conf_sum += side_free_frac

    # A touching border belongs to the OCCLUDER if its silhouette is fully intact
    # (convex fill >= 0.96 AND near-square aspect ratio when touching only one side).
    # Otherwise (notched or visibly cropped), the object is OCCLUDED along the touching side(s).
    # Note: image-frame borders are always clipped.
    at_frame_edge = any(
        (s == "left" and x0 <= 0)
        or (s == "right" and x1 + 1 >= WIDTH)
        or (s == "top" and y0 <= 0)
        or (s == "bottom" and y1 + 1 >= HEIGHT)
        for s in touching_sides
    )
    aspect_cropped = (min(box_w, box_h) / max(box_w, box_h)) < 0.90
    if touching_sides and (not at_frame_edge) and fill_ratio >= 0.96 and not aspect_cropped:
        # Check if opposite side is free and pixels near the touching border form an unbroken edge
        occ_sides = ()
        free_sides_out = ("left", "right", "top", "bottom")
    else:
        occ_sides = tuple(touching_sides)
        free_sides_out = tuple(free_sides)

    return {
        "free_sides": free_sides_out,
        "occluded_sides": occ_sides,
        "boundary_conf": conf_sum / 4.0,
    }


def _refine_side_subpixel(edge_ev: dict, comp: np.ndarray, side: str, coarse_pos: float) -> float:
    """Refine a free outer edge coordinate to sub-pixel precision using raw RGB gradients.

    Note: diff_x[y, x] = rgb[y, x+1] - rgb[y, x] sits between pixel x and x+1,
    whose outer geometric coordinate is exactly x + 1.0.
    """
    ys, xs = np.nonzero(comp)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if side in ("left", "right"):
        edge_ys = ys[xs == (x0 if side == "left" else x1)]
        if edge_ys.size == 0:
            return coarse_pos
        seam_x = (x0 - 1) if side == "left" else x1
        lo = max(0, seam_x - 1)
        hi = min(WIDTH - 1, seam_x + 2)
        if hi <= lo:
            return coarse_pos
        band = edge_ev["gx"][edge_ys, lo:hi]
        weights = band.mean(axis=0)
        # Only refine when there is a crisp background step; keep coarse border if noisy/weak.
        peak_i = int(np.argmax(weights))
        if float(weights[peak_i]) < 20.0:
            return coarse_pos
        # Keep only gradient energy near the peak to avoid pulling in internal 2x2 steps.
        w_clean = np.maximum(0.0, weights - 0.5 * float(weights[peak_i]))
        if float(w_clean.sum()) < 1e-3:
            return coarse_pos
        positions = np.arange(lo, hi, dtype=np.float32) + 1.0
        refined = float(np.sum(positions * w_clean) / np.sum(w_clean))
        return refined if abs(refined - coarse_pos) <= 1.2 else coarse_pos
    else:
        edge_xs = xs[ys == (y0 if side == "top" else y1)]
        if edge_xs.size == 0:
            return coarse_pos
        seam_y = (y0 - 1) if side == "top" else y1
        lo = max(0, seam_y - 1)
        hi = min(HEIGHT - 1, seam_y + 2)
        if hi <= lo:
            return coarse_pos
        band = edge_ev["gy"][lo:hi, edge_xs]
        weights = band.mean(axis=1)
        peak_i = int(np.argmax(weights))
        if float(weights[peak_i]) < 20.0:
            return coarse_pos
        w_clean = np.maximum(0.0, weights - 0.5 * float(weights[peak_i]))
        if float(w_clean.sum()) < 1e-3:
            return coarse_pos
        positions = np.arange(lo, hi, dtype=np.float32) + 1.0
        refined = float(np.sum(positions * w_clean) / np.sum(w_clean))
        return refined if abs(refined - coarse_pos) <= 1.2 else coarse_pos


def _find_object_part_center(
    part_ev: dict,
    comp: np.ndarray,
    candidate_ids: list[int],
    prototypes_by_id: dict[int, Prototype],
) -> tuple[int, float, tuple[float, float] | None]:
    """Read raw texture/part specialist inside a region to identify proto & physical center."""
    interior = part_ev["interior"] & comp
    # If the component is too small/thin for the 2*r+1 interior kernel, fall back to surface vote.
    if int(interior.sum()) < 4:
        return candidate_ids[0], (1.0 if len(candidate_ids) == 1 else 0.5), None

    # First check raw pattern responses strictly inside this component's interior.
    best_id = candidate_ids[0]
    best_peak = -1e9
    peaks: dict[int, float] = {}
    for pid in candidate_ids:
        score_map = part_ev["responses"][pid]
        peak = float(score_map[interior].max())
        peaks[pid] = peak
        if peak > best_peak:
            best_peak = peak
            best_id = pid

    # Identity confidence from margin between competing candidate patterns.
    if len(candidate_ids) == 1:
        id_conf = 1.0
    else:
        vals = sorted(peaks.values(), reverse=True)
        margin = max(0.0, vals[0] - vals[1])
        id_conf = min(1.0, 0.5 + margin / 40.0)

    proto = prototypes_by_id[best_id]
    score_map = part_ev["responses"][best_id]
    # Note: rect_sum index (y, x) corresponds to the seam at (x + 0.5, y + 0.5)? Wait:
    # Let's check exact seam alignment!
    # In padded array with pad=r: cs[r+y, r+x] corresponds to original pixel (y, x).
    # _rect_sum(0, r, 0, r)[y, x] sums padded[y:y+r, x:x+r] -> original [y-r : y, x-r : x].
    # _rect_sum(r, 2*r, r, 2*r)[y, x] sums original [y : y+r, x : x+r].
    # So the exact geometric seam between the 4 quadrants sits at (u = float(x), v = float(y))!
    if proto.pattern_kind == "diag":
        masked = np.where(interior, score_map, -1e9)
        py, px = np.unravel_index(int(np.argmax(masked)), masked.shape)
        if masked[py, px] > 18.0:
            # Local weighted average around peak for sub-pixel precision.
            y0, y1 = max(0, py - 1), min(HEIGHT, py + 2)
            x0, x1 = max(0, px - 1), min(WIDTH, px + 2)
            patch = np.maximum(0.0, np.where(interior[y0:y1, x0:x1], score_map[y0:y1, x0:x1], 0.0) - 0.65 * float(masked[py, px]))
            if float(patch.sum()) > 1e-3:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                return best_id, id_conf, (float(np.sum(xx * patch) / np.sum(patch)), float(np.sum(yy * patch) / np.sum(patch)))
            return best_id, id_conf, (float(px), float(py))
        return best_id, id_conf, None
    else:
        # Horizontal band gives an exact vertical seam y_mid across the whole visible width!
        masked = np.where(interior, score_map, -1e9)
        peak = float(masked.max())
        if peak <= 18.0:
            return best_id, id_conf, None
        # Find the row with peak band contrast inside the object (reliable even if left/right occluded!).
        row_scores = np.full(HEIGHT, -1e9, dtype=np.float32)
        for y in range(HEIGHT):
            cols = interior[y]
            if int(cols.sum()) >= 3:
                row_scores[y] = float(score_map[y, cols].mean())
        py = int(np.argmax(row_scores))
        if row_scores[py] <= 18.0:
            return best_id, id_conf, None
        # Notice: band pattern alone fixes y_mid exactly; x_mid must come from free edge geometry.
        # Return (nan, y_mid) sentinel? Even cleaner: check vertical gradient too? Wait —
        # for band pattern, we store exact y_mid by returning None here and refining via free_edges,
        # OR handle band y-anchor explicitly inside binding!
        return best_id, id_conf, (math.nan, float(py))


def _split_repeated_color_by_parts(
    comp: np.ndarray,
    part_ev: dict,
    candidate_ids: list[int],
    prototypes_by_id: dict[int, Prototype],
) -> list[tuple[np.ndarray, int, float]]:
    """When two objects share the exact same base color, use the raw texture/part
    specialist to separate their pixels into distinct object supports.
    """
    if len(candidate_ids) <= 1:
        return [(comp, candidate_ids[0], 1.0)]

    interior = part_ev["interior"] & comp
    if int(interior.sum()) < 8:
        return [(comp, candidate_ids[0], 0.5)]

    # Check if BOTH prototypes produce strong distinct peaks inside the merged blob.
    scores = np.stack([part_ev["responses"][pid] for pid in candidate_ids], axis=0)
    diag_pid = next((pid for pid in candidate_ids if prototypes_by_id[pid].pattern_kind == "diag"), None)
    band_pid = next((pid for pid in candidate_ids if prototypes_by_id[pid].pattern_kind == "band"), None)
    if diag_pid is None or band_pid is None:
        return [(comp, candidate_ids[0], 0.5)]

    # Pixel-level prototype ownership cue from raw local 2x2 luminance pattern:
    # A pixel inside the diagonal-cross object has opposite-diagonal correlation,
    # while a pixel inside the band object lies in a top-bright/bottom-dark half.
    # For clean separation, detect each object's internal junction peak and assign
    # regions around each peak using a compact distance/score competition.
    diag_map = np.where(interior, part_ev["responses"][diag_pid], -1e9)
    band_map = np.where(interior, part_ev["responses"][band_pid], -1e9)

    has_diag = float(diag_map.max()) > 22.0
    has_band = float(band_map.max()) > 22.0

    # If the blob contains only one pattern, assign the entire component to it.
    if has_diag and not has_band:
        return [(comp, diag_pid, 0.9)]
    if has_band and not has_diag:
        return [(comp, band_pid, 0.9)]
    if not has_diag and not has_band:
        return [(comp, candidate_ids[0], 0.5)]

    # Both peaks exist -> separate objects cleanly using pattern seam geometry
    # (strictly from raw RGB texture evidence!).
    # Note: the diag cross sits at a unique point (dx, dy), while the band seam runs
    # HORIZONTALLY across its entire object (use horizontal median of strong seam pixels,
    # NOT single-pixel argmax which drifts along the seam!).
    dy, dx = np.unravel_index(int(np.argmax(diag_map)), diag_map.shape)
    band_thresh = max(22.0, 0.72 * float(band_map.max()))
    bys, bxs = np.nonzero(band_map >= band_thresh)
    if bxs.size >= 4:
        by = int(round(float(np.median(bys))))
        bx = int(round(float(np.median(bxs))))
    else:
        by, bx = np.unravel_index(int(np.argmax(band_map)), band_map.shape)

    # Check if the two peaks actually coincide (single noisy object falsely triggering both).
    if math.hypot(dx - bx, dy - by) < 6.0 and float(band_map.max()) < float(diag_map.max()) * 1.1:
        best = diag_pid if float(diag_map.max()) >= float(band_map.max()) else band_pid
        return [(comp, best, 0.75)]

    ys, xs = np.nonzero(comp)
    # Assign each pixel to whichever internal junction center is closer.
    d_diag = (xs - dx) ** 2 + (ys - dy) ** 2
    d_band = (xs - bx) ** 2 + (ys - by) ** 2
    m_diag = np.zeros_like(comp)
    m_band = np.zeros_like(comp)
    m_diag[ys[d_diag <= d_band], xs[d_diag <= d_band]] = True
    m_band[ys[d_band < d_diag], xs[d_band < d_diag]] = True

    out = []
    if int(m_diag.sum()) >= 20:
        out.append((m_diag, diag_pid, 0.85))
    if int(m_band.sum()) >= 20:
        out.append((m_band, band_pid, 0.85))
    return out if out else [(comp, diag_pid, 0.5)]


def extract_parallel(
    rgb_u8: np.ndarray,
    prototypes: tuple[Prototype, ...],
    use_boundary: bool = True,
    use_parts: bool = True,
    source_name: str = "parallel_convergent",
) -> list[ObjectPercept]:
    """All specialists read full-resolution raw RGB in parallel, then converge into
    one ObjectPercept per detected object.
    """
    rgb = rgb_u8.astype(np.float32)
    prototypes_by_id = {p.proto_id: p for p in prototypes}

    # --- Parallel extraction directly from raw full-res RGB ---
    surf_ev = _specialist_surface(rgb, prototypes)
    edge_ev = _specialist_edges_subpixel(rgb)
    part_ev = _specialist_parts_texture(rgb, prototypes) if use_parts else None

    percepts: list[ObjectPercept] = []
    groups = surf_ev["groups"]
    nearest_g = surf_ev["nearest_g"]
    fg = surf_ev["fg"]

    for g_idx, (_, candidate_ids) in enumerate(groups):
        mask = fg & (nearest_g == g_idx)
        for comp in _connected_components(mask, min_pixels=24):
            if use_parts and len(candidate_ids) > 1:
                sub_items = _split_repeated_color_by_parts(comp, part_ev, candidate_ids, prototypes_by_id)
            else:
                sub_items = [(comp, candidate_ids[0], 1.0 if len(candidate_ids) == 1 else 0.5)]

            for sub_comp, fallback_pid, split_conf in sub_items:
                ys, xs = np.nonzero(sub_comp)
                centroid_uv = (float(xs.mean() + 0.5), float(ys.mean() + 0.5))
                left, top, right, bottom = _side_coordinates(sub_comp)

                # Specialist 4: boundary ownership directly from raw RGB.
                if use_boundary:
                    b_ev = _specialist_boundary_ownership(rgb, sub_comp)
                    free_sides = b_ev["free_sides"]
                    occ_sides = b_ev["occluded_sides"]
                    b_conf = b_ev["boundary_conf"]
                else:
                    free_sides = ("left", "right", "top", "bottom")
                    occ_sides = ()
                    b_conf = 0.5

                # Specialist 2: refine FREE outer edges to sub-pixel precision on raw RGB.
                if "left" in free_sides:
                    left = _refine_side_subpixel(edge_ev, sub_comp, "left", left)
                if "right" in free_sides:
                    right = _refine_side_subpixel(edge_ev, sub_comp, "right", right)
                if "top" in free_sides:
                    top = _refine_side_subpixel(edge_ev, sub_comp, "top", top)
                if "bottom" in free_sides:
                    bottom = _refine_side_subpixel(edge_ev, sub_comp, "bottom", bottom)

                # Specialist 3: internal part identity + exact internal junction anchor.
                part_center_full: tuple[float, float] | None = None
                part_y_only: float | None = None
                if use_parts:
                    pid, id_conf, p_pt = _find_object_part_center(
                        part_ev,
                        sub_comp,
                        [fallback_pid] if len(sub_items) > 1 else candidate_ids,
                        prototypes_by_id,
                    )
                    if len(sub_items) > 1:
                        id_conf = split_conf
                    if p_pt is not None:
                        if math.isnan(p_pt[0]):
                            part_y_only = p_pt[1]
                        else:
                            part_center_full = p_pt
                else:
                    pid = fallback_pid
                    id_conf = split_conf

                # --- Convergent binding into ONE ObjectPercept ---
                center_uv, est_side, base_anchors = _infer_center_and_anchors(
                    left,
                    top,
                    right,
                    bottom,
                    free_sides,
                    part_center=part_center_full,
                    use_boundary=use_boundary,
                    use_parts=use_parts,
                    centroid_uv=centroid_uv,
                )

                anchors = list(base_anchors)
                # For horizontal-band objects, attach the exact vertical seam anchor
                # when it agrees with any free vertical edge pair.
                if use_parts and part_y_only is not None:
                    has_v_free = "top" in free_sides and "bottom" in free_sides
                    if (not has_v_free) or abs(part_y_only - 0.5 * (top + bottom)) <= 2.5:
                        cx_use = center_uv[0] if center_uv is not None else centroid_uv[0]
                        anchors.append(Anchor(cx_use, part_y_only, "part_y_seam", 2.5))
                        if center_uv is not None:
                            fused_y = (0.7 * 0.5 * (top + bottom) + 0.3 * part_y_only) if has_v_free else part_y_only
                            center_uv = (center_uv[0], fused_y)

                # Cross-specialist agreement: check consistency between geometry & part center.
                if part_center_full is not None and est_side is not None and "left" in free_sides and "right" in free_sides:
                    geom_cx = 0.5 * (left + right)
                    err = abs(geom_cx - part_center_full[0])
                    cue_agreement = max(0.0, 1.0 - err / max(4.0, est_side))
                else:
                    cue_agreement = 0.5 * (id_conf + b_conf)

                percepts.append(
                    ObjectPercept(
                        proto_id=pid,
                        identity_confidence=id_conf,
                        anchors=tuple(anchors),
                        center_uv=center_uv,
                        est_side_px=est_side,
                        free_sides=free_sides,
                        occluded_sides=occ_sides,
                        is_occluded=len(occ_sides) > 0,
                        cue_agreement=cue_agreement,
                        source=source_name,
                    )
                )
    return percepts


# ---------------------------------------------------------------------------
# Stereo triangulation using convergent ObjectPercepts
# ---------------------------------------------------------------------------

def _anchor_map(percept: ObjectPercept) -> dict[str, Anchor]:
    return {a.kind: a for a in percept.anchors}


def triangulate_percept_pair(
    left_p: ObjectPercept,
    right_p: ObjectPercept,
    baseline_m: float,
) -> tuple[float, float, float] | None:
    """Triangulate 3D object center from matched physical anchors across both views.

    Depth Z comes from matched physical points (part junction, free corners, free
    edges, or derived geometric center), NEVER mixing an occluded edge with a free one.
    """
    la = _anchor_map(left_p)
    ra = _anchor_map(right_p)
    common = set(la) & set(ra)

    # Prefer geometric center (averages opposite free sub-pixel edges) when
    # available in both views; otherwise fall back to matched physical invariant
    # anchors (part_center, free corners, free edges) so occlusion never shifts Z!
    preferred_order = (
        ("geom_center",),
        ("part_center",),
        ("corner_tl", "corner_tr", "corner_bl", "corner_br"),
        ("edge_left", "edge_right"),
        ("edge_top", "edge_bottom"),
        ("part_y_seam",),
        ("centroid",),
    )

    disp_samples: list[tuple[float, float]] = []
    for group in preferred_order:
        for kind in group:
            if kind in common:
                d = la[kind].u - ra[kind].u
                if d > 0.5:
                    disp_samples.append((d, la[kind].weight))
        if disp_samples:
            break

    if not disp_samples:
        return None

    total_w = sum(w for _, w in disp_samples)
    disparity = sum(d * w for d, w in disp_samples) / total_w
    if disparity <= 0.0:
        return None

    z = FOCAL_PX * baseline_m / disparity
    if left_p.center_uv is None or right_p.center_uv is None:
        return None
    u_l, v_l = left_p.center_uv
    _, v_r = right_p.center_uv
    x = (u_l - WIDTH / 2.0) * z / FOCAL_PX
    y = (0.5 * (v_l + v_r) - HEIGHT / 2.0) * z / FOCAL_PX
    return x, y, z


# ---------------------------------------------------------------------------
# Evaluation (strict scoring-only use of ground truth)
# ---------------------------------------------------------------------------

def _run_variant(variant: str, rgb: np.ndarray, prototypes: tuple[Prototype, ...]) -> list[ObjectPercept]:
    if variant == "flat_centroid":
        return extract_flat_centroid(rgb, prototypes)
    if variant == "serial_s1":
        return extract_serial(rgb, prototypes, stride=1)
    if variant == "serial_s2":
        return extract_serial(rgb, prototypes, stride=2)
    if variant == "serial_s4":
        return extract_serial(rgb, prototypes, stride=4)
    if variant == "parallel_no_boundary":
        return extract_parallel(rgb, prototypes, use_boundary=False, use_parts=True, source_name=variant)
    if variant == "parallel_no_parts":
        return extract_parallel(rgb, prototypes, use_boundary=True, use_parts=False, source_name=variant)
    if variant == "parallel_convergent":
        return extract_parallel(rgb, prototypes, use_boundary=True, use_parts=True, source_name=variant)
    raise ValueError(f"Unknown variant: {variant}")


def _match_percept_to_gt(percepts: list[ObjectPercept], gt: RenderGroundTruth) -> ObjectPercept | None:
    """For scoring only: find the percept matching this ground-truth object's prototype."""
    matches = [p for p in percepts if p.proto_id == gt.proto_id]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    # Tie-break by proximity to true center for scoring only.
    gc = gt.corners_uv
    true_cx = 0.5 * (gc[0][0] + gc[2][0])
    true_cy = 0.5 * (gc[0][1] + gc[2][1])
    return min(matches, key=lambda p: math.dist(p.center_uv, (true_cx, true_cy)) if p.center_uv else 1e9)


def _summarize_metrics(errors_m: list[float], total: int, center_px_err: list[float], occ_correct: int, occ_total: int, id_correct: int, id_total: int) -> dict:
    return {
        "localized": len(errors_m),
        "total": total,
        "coverage": len(errors_m) / total if total else 0.0,
        "median_error_m": statistics.median(errors_m) if errors_m else None,
        "p90_error_m": sorted(errors_m)[math.ceil(0.9 * len(errors_m)) - 1] if errors_m else None,
        "within_5cm_rate": sum(e <= 0.05 for e in errors_m) / total if total else 0.0,
        "median_center_px_error": statistics.median(center_px_err) if center_px_err else None,
        "identity_accuracy": id_correct / id_total if id_total else 0.0,
        "occlusion_accuracy": occ_correct / occ_total if occ_total else 0.0,
    }


def evaluate(seed: int, scenes: int, baseline_m: float) -> dict:
    results: dict = {}
    for layout in LAYOUTS:
        rng = random.Random(seed)
        layout_res: dict = {}

        # Pre-render scenes once per layout so EVERY variant runs on pixel-identical RGB!
        rendered_scenes = []
        for s_idx in range(scenes):
            scene, prototypes, noise_std = make_scene(rng, layout)
            left_rgb, left_gt = render(scene, camera_x=0.0, noise_std=noise_std, noise_seed=seed + 10_000 + s_idx * 2)
            right_rgb, right_gt = render(scene, camera_x=baseline_m, noise_std=noise_std, noise_seed=seed + 10_001 + s_idx * 2)
            rendered_scenes.append((prototypes, left_rgb, left_gt, right_rgb, right_gt))

        for variant in VARIANTS:
            stats_acc = {
                role: {"errors": [], "px_err": [], "occ_ok": 0, "occ_tot": 0, "id_ok": 0, "id_tot": 0}
                for role in ("near", "far")
            }
            for prototypes, left_rgb, left_gt, right_rgb, right_gt in rendered_scenes:
                left_percepts = _run_variant(variant, left_rgb, prototypes)
                right_percepts = _run_variant(variant, right_rgb, prototypes)

                for role_idx, role in ((0, "near"), (1, "far")):
                    l_gt = left_gt[role_idx]
                    r_gt = right_gt[role_idx]
                    acc = stats_acc[role]
                    acc["id_tot"] += 1
                    acc["occ_tot"] += 1

                    lp = _match_percept_to_gt(left_percepts, l_gt)
                    rp = _match_percept_to_gt(right_percepts, r_gt)
                    if lp is not None:
                        acc["id_ok"] += 1
                        if lp.is_occluded == l_gt.is_occluded:
                            acc["occ_ok"] += 1
                        if lp.center_uv is not None:
                            true_cx = 0.5 * (l_gt.corners_uv[0][0] + l_gt.corners_uv[2][0])
                            true_cy = 0.5 * (l_gt.corners_uv[0][1] + l_gt.corners_uv[2][1])
                            acc["px_err"].append(math.dist(lp.center_uv, (true_cx, true_cy)))

                    if lp is not None and rp is not None:
                        point = triangulate_percept_pair(lp, rp, baseline_m)
                        if point is not None:
                            acc["errors"].append(math.dist(point, l_gt.center))

            layout_res[variant] = {
                role: _summarize_metrics(
                    acc["errors"],
                    scenes,
                    acc["px_err"],
                    acc["occ_ok"],
                    acc["occ_tot"],
                    acc["id_ok"],
                    acc["id_tot"],
                )
                for role, acc in stats_acc.items()
            }
        results[layout] = layout_res
    return results


# ---------------------------------------------------------------------------
# Optional diagnostic visualization (PIL)
# ---------------------------------------------------------------------------

def save_diagnostic_figure(path: str, seed: int, baseline_m: float) -> None:
    """Save a side-by-side PNG showing raw RGB, serial Stage-1 loss, parallel
    specialists (surface, edge, part, boundary), and convergent ObjectPercepts.
    """
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    chosen = None
    for s_idx in range(40):
        scene, prototypes, noise_std = make_scene(rng, "occlusion_noisy")
        rgb, gt = render(scene, camera_x=0.0, noise_std=noise_std, noise_seed=seed + 10_000 + s_idx * 2)
        if gt[1].is_occluded and 0.25 <= gt[1].visible_fraction <= 0.78:
            chosen = (rgb, gt, prototypes)
            break
    if chosen is None:
        return
    rgb_u8, gt, prototypes = chosen
    rgb = rgb_u8.astype(np.float32)

    surf = _specialist_surface(rgb, prototypes)
    edge = _specialist_edges_subpixel(rgb)
    part = _specialist_parts_texture(rgb, prototypes)
    s4_labels = _serial_stage1_labels(rgb_u8, prototypes, stride=4)
    p_serial = extract_serial(rgb_u8, prototypes, stride=4)
    p_parallel = extract_parallel(rgb_u8, prototypes, use_boundary=True, use_parts=True)

    # Build 2x3 diagnostic panels at 320x240 each.
    def _to_pil(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    # Panel 1: Raw RGB (left view)
    pan_raw = _to_pil(rgb_u8)

    # Panel 2: Serial Stage-1 lossy label map (stride 4, upsampled nearest)
    palette = np.array([[18, 20, 24], [225, 82, 68], [58, 198, 104]], dtype=np.uint8)
    s4_rgb = palette[s4_labels]
    pan_s4 = _to_pil(s4_rgb).resize((WIDTH, HEIGHT), resample=Image.Resampling.NEAREST)
    d = ImageDraw.Draw(pan_s4)
    for p in p_serial:
        if p.center_uv:
            cx, cy = p.center_uv
            d.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), outline=(255, 230, 80), width=2)

    # Panel 3: Specialist 1 (Surface membership)
    surf_vis = np.zeros_like(rgb_u8)
    surf_vis[surf["fg"] & (surf["nearest_g"] == 0)] = (225, 82, 68)
    surf_vis[surf["fg"] & (surf["nearest_g"] == 1)] = (58, 198, 104)
    pan_surf = _to_pil(surf_vis)

    # Panel 4: Specialist 2 (Raw RGB edge magnitude)
    gmag = np.sqrt(edge["gx"] ** 2 + edge["gy"] ** 2)
    g_norm = np.clip(gmag * 2.0, 0, 255).astype(np.uint8)
    pan_edge = _to_pil(np.stack([g_norm, g_norm, g_norm], axis=2))

    # Panel 5: Specialist 3 (Internal 2x2 part response)
    r0 = np.clip((part["responses"][0] + 5.0) * 4.0, 0, 255)
    r1 = np.clip((part["responses"][1] + 5.0) * 4.0, 0, 255)
    part_vis = np.stack([r0, r1, np.zeros_like(r0)], axis=2)
    part_vis[~part["interior"]] *= 0.2
    pan_part = _to_pil(part_vis)

    # Panel 6: Convergent ObjectPercepts overlaid on raw RGB (vs true center cross)
    pan_conv = _to_pil(rgb_u8)
    dc = ImageDraw.Draw(pan_conv)
    for role_idx in (0, 1):
        gc = gt[role_idx].corners_uv
        tcx = 0.5 * (gc[0][0] + gc[2][0])
        tcy = 0.5 * (gc[0][1] + gc[2][1])
        dc.line((tcx - 5, tcy, tcx + 5, tcy), fill=(255, 255, 255), width=2)
        dc.line((tcx, tcy - 5, tcx, tcy + 5), fill=(255, 255, 255), width=2)
    for p in p_parallel:
        col = (255, 220, 60) if p.proto_id == 0 else (80, 240, 255)
        for a in p.anchors:
            if a.kind.startswith("corner_"):
                dc.rectangle((a.u - 2, a.v - 2, a.u + 2, a.v + 2), fill=(80, 255, 120))
            elif a.kind == "part_center":
                dc.ellipse((a.u - 4, a.v - 4, a.u + 4, a.v + 4), outline=(255, 80, 255), width=2)
        if p.center_uv:
            cx, cy = p.center_uv
            dc.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), outline=col, width=2)

    titles = [
        "1. Raw RGB (occlusion_noisy)",
        "2. Serial Stage 1 (stride 4) + center",
        "3. Parallel Spec: Surface",
        "4. Parallel Spec: Raw Edges",
        "5. Parallel Spec: Internal Parts (2x2)",
        "6. Convergent ObjectPercept (+ = GT)",
    ]
    panels = [pan_raw, pan_s4, pan_surf, pan_edge, pan_part, pan_conv]
    pad = 8
    header = 22
    out = Image.new("RGB", (3 * WIDTH + 4 * pad, 2 * (HEIGHT + header) + 3 * pad), (12, 14, 18))
    od = ImageDraw.Draw(out)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        col_i = i % 3
        row_i = i // 3
        ox = pad + col_i * (WIDTH + pad)
        oy = pad + row_i * (HEIGHT + header + pad)
        od.text((ox + 4, oy + 4), title, fill=(235, 240, 248))
        out.paste(pan, (ox, oy + header))
    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--scenes", type=int, default=120, help="Scenes per layout")
    parser.add_argument("--baseline-m", type=float, default=0.12)
    parser.add_argument("--save-figure", type=str, default=None, help="Optional PNG diagnostic path")
    args = parser.parse_args()
    if args.scenes < 1:
        parser.error("--scenes must be positive")
    if not math.isfinite(args.baseline_m) or args.baseline_m <= 0:
        parser.error("--baseline-m must be finite and positive")

    payload = {
        "seed": args.seed,
        "scenes_per_layout": args.scenes,
        "baseline_m": args.baseline_m,
        "resolution": [WIDTH, HEIGHT],
        "focal_px": FOCAL_PX,
        "results": evaluate(args.seed, args.scenes, args.baseline_m),
    }
    if args.save_figure:
        save_diagnostic_figure(args.save_figure, args.seed, args.baseline_m)
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
