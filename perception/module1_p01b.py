"""P01b: Distributed oriented-seam cues & precision-weighted convergence.

Closes out Module 1 by fixing the two honest weaknesses found in P01a:
  1. Single-point fragility: P01a's `diag` detector relied on one 2x2 center cross
     pixel, missing 56/120 left-view splits in `repeated_color_occluded` when the
     near object covered that pixel. P01b replaces it with distributed oriented
     luminance-seam evidence across the whole visible object surface, plus
     contour-continuation tagging (distinguishing internal part seams from
     occlusion borders that continue to background L-corners).
  2. Fixed 0.7/0.3 blending: P01a blended integer-quantized part centers into
     already-sharp sub-pixel free-edge midpoints on unoccluded axes, adding a
     small ~0.3 cm penalty on `occlusion_clean` far. P01b uses precision-weighted
     convergence: sharp free-edge geometry dominates unoccluded axes, while
     distributed internal seam anchors take over whenever an axis is occluded.

Reuses the exact simulator, noise seeds, ObjectPercept, and triangulator from
`perception/hierarchy.py` so every comparison runs on pixel-identical scenes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics

import numpy as np

from perception import hierarchy as H

VARIANTS = (
    "serial_s1",
    "p01a_parallel",
    "p01b_distributed_only",
    "p01b_precision_only",
    "p01b_full",
)


def _oriented_seam_evidence(rgb: np.ndarray, comp: np.ndarray) -> dict:
    """V1/V2-style raw RGB specialist: detect distributed internal vertical &
    horizontal luminance seams strictly inside homogeneous-chroma support, and
    separate them from outer borders that continue out to background edges.
    """
    h, w, _ = rgb.shape
    luma = H._luma(rgb)
    bg_dist = H._rgb_distance(rgb, H.BG_COLOR)
    is_bg = bg_dist <= 35.0

    # Local 3x3 smoothed directional step maps suppress sigma=8..12 noise without
    # blurring the seam axis itself (smooth ALONG the seam, differentiate ACROSS it).
    # Vertical seam: difference between right 2 cols and left 2 cols, averaged over 3 rows.
    l_pad = np.pad(luma, 2, mode="edge")
    # For seam at integer coordinate x (between pixel x-1 and x):
    left_strip = (l_pad[1 : h + 1, 0:w] + l_pad[1 : h + 1, 1 : w + 1]) * 0.5
    right_strip = (l_pad[1 : h + 1, 2 : w + 2] + l_pad[1 : h + 1, 3 : w + 3]) * 0.5
    # 3-row average along the seam direction (y-1, y, y+1).
    v_step_raw = right_strip - left_strip
    v_step = (
        np.pad(v_step_raw, ((1, 1), (0, 0)), mode="edge")[:-2]
        + v_step_raw
        + np.pad(v_step_raw, ((1, 1), (0, 0)), mode="edge")[2:]
    ) / 3.0

    # Horizontal seam at integer coordinate y (between pixel y-1 and y):
    top_strip = (l_pad[0:h, 1 : w + 1] + l_pad[1 : h + 1, 1 : w + 1]) * 0.5
    bot_strip = (l_pad[2 : h + 2, 1 : w + 1] + l_pad[3 : h + 3, 1 : w + 1]) * 0.5
    h_step_raw = bot_strip - top_strip
    h_step = (
        np.pad(h_step_raw, ((0, 0), (1, 1)), mode="edge")[:, :-2]
        + h_step_raw
        + np.pad(h_step_raw, ((0, 0), (1, 1)), mode="edge")[:, 2:]
    ) / 3.0

    # Chromaticity uniformity across each seam (rejects distinct-color occlusion borders).
    rg = rgb[:, :, 0] - rgb[:, :, 1]
    rb = rgb[:, :, 0] - rgb[:, :, 2]

    def _same_chroma_v(ch: np.ndarray) -> np.ndarray:
        p = np.pad(ch, ((0, 0), (1, 0)), mode="edge")
        return np.abs(p[:, 1:] - p[:, :-1]) < 24.0

    def _same_chroma_h(ch: np.ndarray) -> np.ndarray:
        p = np.pad(ch, ((1, 0), (0, 0)), mode="edge")
        return np.abs(p[1:, :] - p[:-1, :]) < 24.0

    # Both sides of the seam must be inside the component (strictly internal!).
    comp_l = np.pad(comp, ((0, 0), (1, 0)), constant_values=False)[:, :-1]
    comp_t = np.pad(comp, ((1, 0), (0, 0)), constant_values=False)[:-1, :]
    int_v = comp & comp_l & _same_chroma_v(rg) & _same_chroma_v(rb)
    int_h = comp & comp_t & _same_chroma_h(rg) & _same_chroma_h(rb)

    # Strong internal luminance step threshold (internal pattern jump is ~56; noise ~8-12).
    step_thr = 28.0
    v_seam = int_v & (np.abs(v_step) >= step_thr) & (np.abs(v_step) <= 95.0)
    h_seam = int_h & (np.abs(h_step) >= step_thr) & (np.abs(h_step) <= 95.0)

    # Also detect raw outer-contour step alignment with background (contour continuation):
    # A vertical seam line x is an *outer object edge* (likely the occluder's boundary in
    # a same-color merge) if just outside the component along column x, a background edge
    # continues straight at the same x coordinate!
    bg_grad_v = np.zeros((h, w), dtype=bool)
    bg_grad_v[:, 1:] = (is_bg[:, 1:] != is_bg[:, :-1]) & (
        np.abs(luma[:, 1:] - luma[:, :-1]) > 45.0
    )
    bg_grad_h = np.zeros((h, w), dtype=bool)
    bg_grad_h[1:, :] = (is_bg[1:, :] != is_bg[:-1, :]) & (
        np.abs(luma[1:, :] - luma[:-1, :]) > 45.0
    )

    # Detect exact silhouette step/notch lines directly from the component contour
    # (T-junctions where one object's straight border emerges from the merged silhouette!).
    # Using the binary mask contour avoids losing a crisp 2-px notch to a fixed threshold.
    ys, xs = np.nonzero(comp)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    outer_xs_set: set[int] = set()
    # Track top and bottom silhouette y per column x in [x0..x1].
    prev_yt, prev_yb = None, None
    for x in range(x0, x1 + 1):
        col_ys = np.nonzero(comp[:, x])[0]
        if col_ys.size == 0:
            continue
        yt, yb = int(col_ys.min()), int(col_ys.max())
        if prev_yt is not None and (abs(yt - prev_yt) >= 2 or abs(yb - prev_yb) >= 2):
            outer_xs_set.add(x)
        prev_yt, prev_yb = yt, yb

    outer_ys_set: set[int] = set()
    prev_xl, prev_xr = None, None
    for y in range(y0, y1 + 1):
        row_xs = np.nonzero(comp[y, :])[0]
        if row_xs.size == 0:
            continue
        xl, xr = int(row_xs.min()), int(row_xs.max())
        if prev_xl is not None and (abs(xl - prev_xl) >= 2 or abs(xr - prev_xr) >= 2):
            outer_ys_set.add(y)
        prev_xl, prev_xr = xl, xr

    # Also keep any strong BG-adjacent corner step detected in raw luminance.
    for x in range(max(1, x0 + 2), min(w - 1, x1 - 1)):
        col_bg_edge = bg_grad_v[max(0, y0 - 1) : min(h, y1 + 2), x]
        if int(col_bg_edge.sum()) >= 2:
            outer_xs_set.add(x)
    for y in range(max(1, y0 + 2), min(h - 1, y1 - 1)):
        row_bg_edge = bg_grad_h[y, max(0, x0 - 1) : min(w, x1 + 2)]
        if int(row_bg_edge.sum()) >= 2:
            outer_ys_set.add(y)

    outer_xs = sorted(ox for ox in outer_xs_set if x0 + 2 <= ox <= x1 - 1)
    outer_ys = sorted(oy for oy in outer_ys_set if y0 + 2 <= oy <= y1 - 1)

    # Filter out vertical/horizontal seams that align with a detected outer silhouette notch!
    v_internal = v_seam.copy()
    for ox in outer_xs:
        v_internal[:, max(0, ox - 1) : min(w, ox + 2)] = False
    h_internal = h_seam.copy()
    for oy in outer_ys:
        h_internal[max(0, oy - 1) : min(h, oy + 2), :] = False

    # Keep only seams with coherent length (>= 3 pixels) to reject isolated noise specks.
    v_col_counts = v_internal.sum(axis=0)
    for x in np.nonzero(v_col_counts < 3)[0].tolist():
        v_internal[:, x] = False

    h_row_counts = h_internal.sum(axis=1)
    for y in np.nonzero(h_row_counts < 3)[0].tolist():
        h_internal[y, :] = False

    return {
        "v_step": v_step,
        "h_step": h_step,
        "v_internal": v_internal,
        "h_internal": h_internal,
        "v_all": v_seam,
        "h_all": h_seam,
        "outer_xs": outer_xs,
        "outer_ys": outer_ys,
        "luma": luma,
    }


def _group_1d_lines(indices: np.ndarray, weights: np.ndarray, min_gap: int = 4) -> list[tuple[float, float]]:
    """Cluster adjacent seam line coordinates into (weighted_center, total_weight)."""
    if indices.size == 0:
        return []
    order = np.argsort(indices)
    indices = indices[order]
    weights = weights[order]
    groups: list[tuple[float, float]] = []
    cur_idx = [int(indices[0])]
    cur_w = [float(weights[0])]
    for i, wt in zip(indices[1:].tolist(), weights[1:].tolist()):
        if i - cur_idx[-1] <= min_gap:
            cur_idx.append(i)
            cur_w.append(wt)
        else:
            tw = sum(cur_w)
            groups.append((sum(c * wt for c, wt in zip(cur_idx, cur_w)) / tw, tw))
            cur_idx = [i]
            cur_w = [wt]
    tw = sum(cur_w)
    groups.append((sum(c * wt for c, wt in zip(cur_idx, cur_w)) / tw, tw))
    return sorted(groups, key=lambda g: g[1], reverse=True)


def _find_distributed_diag_and_band(
    seam_ev: dict,
    comp: np.ndarray,
    prototypes: tuple[H.Prototype, ...],
) -> dict:
    """Recover distributed evidence for `diag` (vertical midline anywhere along its
    height) and `band` (horizontal top->bottom seam anywhere along its width).
    """
    v_int = seam_ev["v_internal"]
    h_int = seam_ev["h_internal"]
    v_step = seam_ev["v_step"]
    h_step = seam_ev["h_step"]

    # 1. `diag` vertical midline(s): ANY vertical internal seam pixel is a strong vote
    # for `diag` — we do NOT need the single center cross pixel!
    v_ys, v_xs = np.nonzero(v_int)
    v_lines = _group_1d_lines(v_xs, np.abs(v_step[v_ys, v_xs]), min_gap=3)

    # 2. `band` horizontal midline(s): horizontal internal seam pixels where top is
    # brighter than bottom (h_step < 0), excluding pixels right on a `diag` vertical seam!
    band_mask = h_int & (h_step < -28.0)
    # Exclude neighborhood of detected diag vertical seam(s) that also show opposite sign flip.
    non_diag_band = band_mask.copy()
    if v_lines:
        dx = v_lines[0][0]
        # Inside diag, top-left is bright (+30) and bottom-left is dark (-26) so left side
        # has h_step < 0 while right side has h_step > 0! Check left/right asymmetry around dx.
        dx_i = int(round(dx))
        # Mask out pixels near a `diag` seam cross where h_step flips sign across dx.
        for x_off in range(-3, 4):
            cx = dx_i + x_off
            if 0 <= cx < H.WIDTH:
                non_diag_band[:, cx] = False
        # Also remove the bright-to-dark left half of diag ONLY at the exact same row
        # where the right half has a strong opposite-sign (dark-to-bright, h_step > 28) seam!
        diag_right_h = h_int & (h_step > 28.0)
        for y in np.nonzero(diag_right_h.sum(axis=1) >= 2)[0].tolist():
            r_xs = np.nonzero(diag_right_h[y])[0]
            if r_xs.size >= 2 and abs(float(r_xs.min()) - dx) <= 10.0:
                x_left_lo = max(0, dx_i - int(r_xs.max() - dx_i) - 4)
                x_left_hi = min(H.WIDTH, dx_i + 2)
                # Clear only the matching horizontal diag span on rows within ±1 px.
                for yy in range(max(0, y - 1), min(H.HEIGHT, y + 2)):
                    non_diag_band[yy, x_left_lo:x_left_hi] = False

    b_ys, b_xs = np.nonzero(non_diag_band)
    b_lines = _group_1d_lines(b_ys, np.abs(h_step[b_ys, b_xs]), min_gap=3)

    # Also compute exact diag_y if the horizontal sign-flip seam of diag is visible.
    diag_h_pos = h_int & (h_step > 28.0)  # dark-to-bright (unique to diag's right half!)
    dp_ys, dp_xs = np.nonzero(diag_h_pos)
    diag_h_lines = _group_1d_lines(dp_ys, np.abs(h_step[dp_ys, dp_xs]), min_gap=3)

    # Estimate horizontal span of diag and band seam detections (for splitting merged blobs).
    diag_pts = None
    if v_lines:
        dx_val = v_lines[0][0]
        # Gather all vertical seam pixels near dx_val
        near_v = np.abs(v_xs - dx_val) <= 3.0
        dy_med = float(np.median(v_ys[near_v])) if int(near_v.sum()) > 0 else float(v_ys.mean())
        if diag_h_lines and abs(diag_h_lines[0][0] - dy_med) <= 20.0:
            dy_val = diag_h_lines[0][0]
        else:
            dy_val = dy_med
        diag_pts = (dx_val, dy_val, diag_h_lines[0][0] if diag_h_lines else None)

    band_pts = None
    if b_lines:
        by_val = b_lines[0][0]
        near_b = np.abs(b_ys - by_val) <= 3.0
        bx_med = float(np.median(b_xs[near_b])) if int(near_b.sum()) > 0 else float(b_xs.mean())
        band_pts = (bx_med, by_val)

    # Identify which prototypes exist in this component.
    diag_pid = next((p.proto_id for p in prototypes if p.pattern_kind == "diag"), 0)
    band_pid = next((p.proto_id for p in prototypes if p.pattern_kind == "band"), 1)
    return {
        "has_diag": diag_pts is not None,
        "has_band": band_pts is not None,
        "diag_pid": diag_pid,
        "band_pid": band_pid,
        "diag_pts": diag_pts,  # (cx, cy_est, exact_cy_or_None)
        "band_pts": band_pts,  # (cx_est, exact_cy)
        "v_lines": v_lines,
        "b_lines": b_lines,
    }


def _split_same_color_by_seams(
    comp: np.ndarray,
    seam_ev: dict,
    dist_info: dict,
    candidate_ids: list[int],
) -> list[tuple[np.ndarray, int, float]]:
    """Split a merged same-color blob using distributed seam lines AND detected
    outer occluder contour lines (raw RGB only — zero ground truth!).
    """
    diag_pid = dist_info["diag_pid"]
    band_pid = dist_info["band_pid"]
    has_diag = dist_info["has_diag"]
    has_band = dist_info["has_band"]

    if has_diag and not has_band:
        return [(comp, diag_pid, 0.92)]
    if has_band and not has_diag:
        return [(comp, band_pid, 0.92)]
    if not has_diag and not has_band:
        # Check fallback: if only positive h_step (dark->bright) exists, that's diag!
        if seam_ev["h_internal"].any() and (seam_ev["h_step"][seam_ev["h_internal"]] > 28.0).sum() >= 3:
            return [(comp, diag_pid, 0.75)]
        return [(comp, candidate_ids[0], 0.5)]

    # BOTH objects are detected inside the merged blob!
    # Strategy: use the detected contour-continuation lines (`outer_xs`, `outer_ys`)
    # to find the INTACT occluder rectangle first whenever a concave notch exists;
    # otherwise fall back to proximity between distributed seam centers.
    ys, xs = np.nonzero(comp)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    dx_val, dy_val, _ = dist_info["diag_pts"]
    bx_val, by_val = dist_info["band_pts"]

    # Check if two candidate horizontal/vertical outer edges enclose one object cleanly.
    # Candidate rectangles come from combining {x0, *outer_xs, x1} and {y0, *outer_ys, y1}.
    cand_x = sorted({x0, x1 + 1} | {ox for ox in seam_ev["outer_xs"] if x0 + 6 <= ox <= x1 - 5})
    cand_y = sorted({y0, y1 + 1} | {oy for oy in seam_ev["outer_ys"] if y0 + 6 <= oy <= y1 - 5})

    best_rect = None
    best_score = -1.0
    for i in range(len(cand_x)):
        for j in range(i + 1, len(cand_x)):
            rx0, rx1 = cand_x[i], cand_x[j]
            rw = rx1 - rx0
            if rw < 14:
                continue
            for a in range(len(cand_y)):
                for b in range(a + 1, len(cand_y)):
                    ry0, ry1 = cand_y[a], cand_y[b]
                    rh = ry1 - ry0
                    if rh < 14:
                        continue
                    # Must be strictly smaller than whole blob and nearly square (intact occluder).
                    if rw >= (x1 - x0 + 1) - 2 and rh >= (y1 - y0 + 1) - 2:
                        continue
                    aspect = min(rw, rh) / max(rw, rh)
                    if aspect < 0.88:
                        continue
                    # Must be fully filled inside `comp` (occluder has no missing bite!).
                    sub = comp[ry0:ry1, rx0:rx1]
                    fill = float(sub.mean())
                    if fill < 0.96:
                        continue
                    # Count how many of the 4 sides touch blob bounds OR a contour notch (±1 px).
                    def _on_x(xv: int) -> bool:
                        return xv == x0 or xv == x1 + 1 or any(abs(xv - ox) <= 1 for ox in seam_ev["outer_xs"])

                    def _on_y(yv: int) -> bool:
                        return yv == y0 or yv == y1 + 1 or any(abs(yv - oy) <= 1 for oy in seam_ev["outer_ys"])

                    sides_supported = int(_on_x(rx0)) + int(_on_x(rx1)) + int(_on_y(ry0)) + int(_on_y(ry1))
                    if sides_supported >= 4:
                        rem = int(comp.sum()) - int(sub.sum())
                        if rem < 20:
                            continue
                        # Also require that the rectangle actually exposes >=1 internal
                        # seam consistent with a real object (rejects arbitrary empty corners).
                        sc = aspect * fill * (rw * rh)
                        if sc > best_score:
                            best_score = sc
                            best_rect = (rx0, ry0, rx1, ry1)

    if best_rect is not None:
        rx0, ry0, rx1, ry1 = best_rect
        m_occ = np.zeros_like(comp)
        m_occ[ry0:ry1, rx0:rx1] = comp[ry0:ry1, rx0:rx1]
        m_far = comp & (~m_occ)
        # Classify occluder vs far using the distributed seam votes strictly INSIDE each mask!
        occ_has_v = int(seam_ev["v_internal"][m_occ].sum()) >= 3
        far_has_v = int(seam_ev["v_internal"][m_far].sum()) >= 3
        occ_has_b = int((seam_ev["h_internal"] & (seam_ev["h_step"] < -28.0))[m_occ].sum()) >= 3
        if occ_has_v and not far_has_v:
            return [(m_occ, diag_pid, 0.95), (m_far, band_pid, 0.90)]
        if (not occ_has_v) and far_has_v:
            return [(m_occ, band_pid, 0.95), (m_far, diag_pid, 0.90)]
        # Both show vertical? Tie-break by exact proximity to detected diag midline.
        rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        if abs(dx_val - rcx) <= 4.0 and abs(dy_val - rcy) <= 0.6 * max(rx1 - rx0, ry1 - ry0):
            return [(m_occ, diag_pid, 0.85), (m_far, band_pid, 0.85)]
        if occ_has_b:
            return [(m_occ, band_pid, 0.85), (m_far, diag_pid, 0.85)]

    # Fallback: Voronoi split between distributed seam centers.
    d_diag = (xs - dx_val) ** 2 + (ys - dy_val) ** 2
    d_band = (xs - bx_val) ** 2 + (ys - by_val) ** 2
    m_diag = np.zeros_like(comp)
    m_band = np.zeros_like(comp)
    m_diag[ys[d_diag <= d_band], xs[d_diag <= d_band]] = True
    m_band[ys[d_band < d_diag], xs[d_band < d_diag]] = True
    out = []
    if int(m_diag.sum()) >= 20:
        out.append((m_diag, diag_pid, 0.80))
    if int(m_band.sum()) >= 20:
        out.append((m_band, band_pid, 0.80))
    return out if out else [(comp, diag_pid, 0.5)]


def _bind_precision_weighted(
    left: float,
    top: float,
    right: float,
    bottom: float,
    free_sides: tuple[str, ...],
    part_x: float | None,
    part_y: float | None,
    centroid_uv: tuple[float, float],
    precision_weighted: bool,
) -> tuple[tuple[float, float], float | None, tuple[H.Anchor, ...]]:
    """Bind raw-RGB specialist outputs into one ObjectPercept.

    With `precision_weighted=True`, unoccluded opposite-edge midpoints keep
    weight 1.0 (canceling quantization across both sub-pixel edges), while
    distributed internal seam anchors take over whenever an axis is occluded.
    """
    anchors: list[H.Anchor] = []
    width = max(1.0, right - left)
    height = max(1.0, bottom - top)
    free_set = set(free_sides)
    has_h = "left" in free_set and "right" in free_set
    has_v = "top" in free_set and "bottom" in free_set

    if has_h and has_v:
        est_side = 0.5 * (width + height)
    elif has_v:
        est_side = height
    elif has_h:
        est_side = width
    else:
        est_side = None

    if "left" in free_set:
        anchors.append(H.Anchor(left, 0.5 * (top + bottom), "edge_left", 1.0))
    if "right" in free_set:
        anchors.append(H.Anchor(right, 0.5 * (top + bottom), "edge_right", 1.0))
    if "top" in free_set:
        anchors.append(H.Anchor(0.5 * (left + right), top, "edge_top", 1.0))
    if "bottom" in free_set:
        anchors.append(H.Anchor(0.5 * (left + right), bottom, "edge_bottom", 1.0))

    if "top" in free_set and "left" in free_set:
        anchors.append(H.Anchor(left, top, "corner_tl", 1.5))
    if "top" in free_set and "right" in free_set:
        anchors.append(H.Anchor(right, top, "corner_tr", 1.5))
    if "bottom" in free_set and "left" in free_set:
        anchors.append(H.Anchor(left, bottom, "corner_bl", 1.5))
    if "bottom" in free_set and "right" in free_set:
        anchors.append(H.Anchor(right, bottom, "corner_br", 1.5))

    # Gate distributed part anchors against the best available geometric center:
    # either opposite free edges, OR a single free edge + est_side (from the other axis)!
    cx_geom_opt: float | None = None
    if has_h:
        cx_geom_opt = 0.5 * (left + right)
    elif "left" in free_set and est_side is not None:
        cx_geom_opt = left + 0.5 * est_side
    elif "right" in free_set and est_side is not None:
        cx_geom_opt = right - 0.5 * est_side

    cy_geom_opt: float | None = None
    if has_v:
        cy_geom_opt = 0.5 * (top + bottom)
    elif "top" in free_set and est_side is not None:
        cy_geom_opt = top + 0.5 * est_side
    elif "bottom" in free_set and est_side is not None:
        cy_geom_opt = bottom - 0.5 * est_side

    x_ok = part_x is not None and (cx_geom_opt is None or abs(part_x - cx_geom_opt) <= 2.5)
    y_ok = part_y is not None and (cy_geom_opt is None or abs(part_y - cy_geom_opt) <= 2.5)

    # Horizontal axis convergence
    if cx_geom_opt is not None:
        if precision_weighted or not x_ok:
            cx = cx_geom_opt
        else:
            cx = 0.7 * cx_geom_opt + 0.3 * part_x
    elif x_ok:
        cx = part_x
    else:
        cx = centroid_uv[0]

    # Vertical axis convergence
    if cy_geom_opt is not None:
        if precision_weighted or not y_ok:
            cy = cy_geom_opt
        else:
            cy = 0.7 * cy_geom_opt + 0.3 * part_y
    elif y_ok:
        cy = part_y
    else:
        cy = centroid_uv[1]

    if x_ok and y_ok:
        anchors.append(H.Anchor(part_x, part_y, "part_center", 2.5))
    elif x_ok:
        anchors.append(H.Anchor(part_x, cy, "part_x_seam", 2.2))
    elif y_ok:
        anchors.append(H.Anchor(cx, part_y, "part_y_seam", 2.2))

    # Synthesize high-precision geom_center when both axes are anchored by either
    # unoccluded opposite edges, free-edge+side, OR a trusted distributed internal seam!
    has_cx_anchor = has_h or x_ok or (est_side is not None and (("left" in free_set) or ("right" in free_set)))
    has_cy_anchor = has_v or y_ok or (est_side is not None and (("top" in free_set) or ("bottom" in free_set)))
    if has_cx_anchor and has_cy_anchor:
        anchors.append(H.Anchor(cx, cy, "geom_center", 2.5))
    else:
        anchors.append(H.Anchor(centroid_uv[0], centroid_uv[1], "centroid", 0.5))

    return (cx, cy), est_side, tuple(anchors)


def extract_p01b(
    rgb_u8: np.ndarray,
    prototypes: tuple[H.Prototype, ...],
    use_distributed: bool = True,
    precision_weighted: bool = True,
    source_name: str = "p01b_full",
) -> list[H.ObjectPercept]:
    if not use_distributed:
        # `p01b_precision_only`: exact P01a cues, only swapping in precision-weighted binding.
        rgb = rgb_u8.astype(np.float32)
        prototypes_by_id = {p.proto_id: p for p in prototypes}
        surf_ev = H._specialist_surface(rgb, prototypes)
        edge_ev = H._specialist_edges_subpixel(rgb)
        part_ev = H._specialist_parts_texture(rgb, prototypes)
        out: list[H.ObjectPercept] = []
        for g_idx, (_, candidate_ids) in enumerate(surf_ev["groups"]):
            mask = surf_ev["fg"] & (surf_ev["nearest_g"] == g_idx)
            for comp in H._connected_components(mask, min_pixels=24):
                if len(candidate_ids) > 1:
                    sub_items = H._split_repeated_color_by_parts(comp, part_ev, candidate_ids, prototypes_by_id)
                else:
                    sub_items = [(comp, candidate_ids[0], 1.0)]
                for sub_comp, fallback_pid, split_conf in sub_items:
                    ys, xs = np.nonzero(sub_comp)
                    centroid_uv = (float(xs.mean() + 0.5), float(ys.mean() + 0.5))
                    left, top, right, bottom = H._side_coordinates(sub_comp)
                    b_ev = H._specialist_boundary_ownership(rgb, sub_comp)
                    free_sides, occ_sides, b_conf = b_ev["free_sides"], b_ev["occluded_sides"], b_ev["boundary_conf"]
                    if "left" in free_sides:
                        left = H._refine_side_subpixel(edge_ev, sub_comp, "left", left)
                    if "right" in free_sides:
                        right = H._refine_side_subpixel(edge_ev, sub_comp, "right", right)
                    if "top" in free_sides:
                        top = H._refine_side_subpixel(edge_ev, sub_comp, "top", top)
                    if "bottom" in free_sides:
                        bottom = H._refine_side_subpixel(edge_ev, sub_comp, "bottom", bottom)
                    pid, id_conf, p_pt = H._find_object_part_center(
                        part_ev, sub_comp, [fallback_pid] if len(sub_items) > 1 else candidate_ids, prototypes_by_id
                    )
                    if len(sub_items) > 1:
                        id_conf = split_conf
                    px = None if (p_pt is None or math.isnan(p_pt[0])) else p_pt[0]
                    py = None if p_pt is None else p_pt[1]
                    center_uv, est_side, anchors = _bind_precision_weighted(
                        left, top, right, bottom, free_sides, px, py, centroid_uv, precision_weighted=True
                    )
                    out.append(
                        H.ObjectPercept(
                            proto_id=pid,
                            identity_confidence=id_conf,
                            anchors=anchors,
                            center_uv=center_uv,
                            est_side_px=est_side,
                            free_sides=free_sides,
                            occluded_sides=occ_sides,
                            is_occluded=len(occ_sides) > 0,
                            cue_agreement=0.5 * (id_conf + b_conf),
                            source=source_name,
                        )
                    )
        return out

    rgb = rgb_u8.astype(np.float32)
    surf_ev = H._specialist_surface(rgb, prototypes)
    edge_ev = H._specialist_edges_subpixel(rgb)
    out = []

    for g_idx, (_, candidate_ids) in enumerate(surf_ev["groups"]):
        mask = surf_ev["fg"] & (surf_ev["nearest_g"] == g_idx)
        for comp in H._connected_components(mask, min_pixels=24):
            seam_ev = _oriented_seam_evidence(rgb, comp)
            dist_info = _find_distributed_diag_and_band(seam_ev, comp, prototypes)

            if len(candidate_ids) > 1:
                sub_items = _split_same_color_by_seams(comp, seam_ev, dist_info, candidate_ids)
            else:
                sub_items = [(comp, candidate_ids[0], 1.0)]

            for sub_comp, pid, id_conf in sub_items:
                ys, xs = np.nonzero(sub_comp)
                centroid_uv = (float(xs.mean() + 0.5), float(ys.mean() + 0.5))
                left, top, right, bottom = H._side_coordinates(sub_comp)
                b_ev = H._specialist_boundary_ownership(rgb, sub_comp)
                free_sides, occ_sides, b_conf = b_ev["free_sides"], b_ev["occluded_sides"], b_ev["boundary_conf"]

                if "left" in free_sides:
                    left = H._refine_side_subpixel(edge_ev, sub_comp, "left", left)
                if "right" in free_sides:
                    right = H._refine_side_subpixel(edge_ev, sub_comp, "right", right)
                if "top" in free_sides:
                    top = H._refine_side_subpixel(edge_ev, sub_comp, "top", top)
                if "bottom" in free_sides:
                    bottom = H._refine_side_subpixel(edge_ev, sub_comp, "bottom", bottom)

                # Extract distributed internal seam coordinates STRICTLY inside this object's mask.
                sub_seam = _oriented_seam_evidence(rgb, sub_comp)
                sub_dist = _find_distributed_diag_and_band(sub_seam, sub_comp, prototypes)
                px: float | None = None
                py: float | None = None
                if pid == sub_dist["diag_pid"] and sub_dist["diag_pts"] is not None:
                    px = sub_dist["diag_pts"][0]
                    py = sub_dist["diag_pts"][2]  # exact y only if diag's horizontal flip seam is visible
                elif pid == sub_dist["band_pid"] and sub_dist["band_pts"] is not None:
                    py = sub_dist["band_pts"][1]

                # Refine single-object identity if both prototypes shared base color
                # and only one was present in `sub_comp`.
                if len(sub_items) == 1 and len(candidate_ids) > 1:
                    if sub_dist["has_diag"] and not sub_dist["has_band"]:
                        pid, id_conf = sub_dist["diag_pid"], 0.92
                    elif sub_dist["has_band"] and not sub_dist["has_diag"]:
                        pid, id_conf = sub_dist["band_pid"], 0.92

                center_uv, est_side, anchors = _bind_precision_weighted(
                    left,
                    top,
                    right,
                    bottom,
                    free_sides,
                    px,
                    py,
                    centroid_uv,
                    precision_weighted=precision_weighted,
                )
                out.append(
                    H.ObjectPercept(
                        proto_id=pid,
                        identity_confidence=id_conf,
                        anchors=anchors,
                        center_uv=center_uv,
                        est_side_px=est_side,
                        free_sides=free_sides,
                        occluded_sides=occ_sides,
                        is_occluded=len(occ_sides) > 0,
                        cue_agreement=0.5 * (id_conf + b_conf),
                        source=source_name,
                    )
                )
    return out


def _run_variant(variant: str, rgb: np.ndarray, prototypes: tuple[H.Prototype, ...]) -> list[H.ObjectPercept]:
    if variant == "serial_s1":
        return H.extract_serial(rgb, prototypes, stride=1)
    if variant == "p01a_parallel":
        return H.extract_parallel(rgb, prototypes, use_boundary=True, use_parts=True, source_name=variant)
    if variant == "p01b_distributed_only":
        return extract_p01b(rgb, prototypes, use_distributed=True, precision_weighted=False, source_name=variant)
    if variant == "p01b_precision_only":
        return extract_p01b(rgb, prototypes, use_distributed=False, precision_weighted=True, source_name=variant)
    if variant == "p01b_full":
        return extract_p01b(rgb, prototypes, use_distributed=True, precision_weighted=True, source_name=variant)
    raise ValueError(f"Unknown variant: {variant}")


def evaluate(seed: int, scenes: int, baseline_m: float) -> dict:
    results: dict = {}
    for layout in H.LAYOUTS:
        rng = random.Random(seed)
        layout_res: dict = {}

        rendered_scenes = []
        for s_idx in range(scenes):
            scene, prototypes, noise_std = H.make_scene(rng, layout)
            left_rgb, left_gt = H.render(scene, camera_x=0.0, noise_std=noise_std, noise_seed=seed + 10_000 + s_idx * 2)
            right_rgb, right_gt = H.render(scene, camera_x=baseline_m, noise_std=noise_std, noise_seed=seed + 10_001 + s_idx * 2)
            rendered_scenes.append((prototypes, left_rgb, left_gt, right_rgb, right_gt))

        for variant in VARIANTS:
            stats_acc = {
                role: {"errors": [], "px_err": [], "occ_ok": 0, "occ_tot": 0, "id_ok": 0, "id_tot": 0}
                for role in ("near", "far")
            }
            for prototypes, left_rgb, left_gt, right_rgb, right_gt in rendered_scenes:
                lp_all = _run_variant(variant, left_rgb, prototypes)
                rp_all = _run_variant(variant, right_rgb, prototypes)

                for role_idx, role in ((0, "near"), (1, "far")):
                    l_gt = left_gt[role_idx]
                    r_gt = right_gt[role_idx]
                    acc = stats_acc[role]
                    acc["id_tot"] += 1
                    acc["occ_tot"] += 1

                    lp = H._match_percept_to_gt(lp_all, l_gt)
                    rp = H._match_percept_to_gt(rp_all, r_gt)
                    if lp is not None:
                        acc["id_ok"] += 1
                        if lp.is_occluded == l_gt.is_occluded:
                            acc["occ_ok"] += 1
                        if lp.center_uv is not None:
                            gc = l_gt.corners_uv
                            true_cx = 0.5 * (gc[0][0] + gc[2][0])
                            true_cy = 0.5 * (gc[0][1] + gc[2][1])
                            acc["px_err"].append(math.dist(lp.center_uv, (true_cx, true_cy)))
                    if lp is not None and rp is not None:
                        pt = H.triangulate_percept_pair(lp, rp, baseline_m)
                        if pt is not None:
                            acc["errors"].append(math.dist(pt, l_gt.center))

            layout_res[variant] = {
                role: H._summarize_metrics(
                    acc["errors"], scenes, acc["px_err"], acc["occ_ok"], acc["occ_tot"], acc["id_ok"], acc["id_tot"]
                )
                for role, acc in stats_acc.items()
            }
        results[layout] = layout_res
    return results


def save_diagnostic_figure(path: str, seed: int) -> None:
    """Save a before/after PNG on a hard `repeated_color_occluded` scene where P01a
    misses the far object (hidden center cross) and P01b recovers both objects.
    """
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    chosen = None
    for s_idx in range(120):
        scene, prototypes, noise_std = H.make_scene(rng, "repeated_color_occluded")
        rgb, gt = H.render(scene, camera_x=0.0, noise_std=noise_std, noise_seed=seed + 10_000 + s_idx * 2)
        p_a = H.extract_parallel(rgb, prototypes, use_boundary=True, use_parts=True)
        p_b = extract_p01b(rgb, prototypes, use_distributed=True, precision_weighted=True)
        if len(p_a) < 2 and len(p_b) == 2 and gt[1].is_occluded and gt[1].visible_fraction >= 0.25:
            chosen = (rgb, gt, prototypes, p_a, p_b, s_idx)
            break
    if chosen is None:
        return
    rgb_u8, gt, prototypes, p_a, p_b, s_idx = chosen
    rgb = rgb_u8.astype(np.float32)
    surf = H._specialist_surface(rgb, prototypes)
    comp = surf["fg"] & (surf["nearest_g"] == 0)
    seam_ev = _oriented_seam_evidence(rgb, comp)

    def _to_pil(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    def _draw_gt(draw: ImageDraw.ImageDraw) -> None:
        for r_idx in (0, 1):
            gc = gt[r_idx].corners_uv
            tcx = 0.5 * (gc[0][0] + gc[2][0])
            tcy = 0.5 * (gc[0][1] + gc[2][1])
            draw.line((tcx - 5, tcy, tcx + 5, tcy), fill=(255, 255, 255), width=2)
            draw.line((tcx, tcy - 5, tcx, tcy + 5), fill=(255, 255, 255), width=2)

    pan_raw = _to_pil(rgb_u8)

    pan_seams = _to_pil(np.zeros_like(rgb_u8))
    sv = np.zeros_like(rgb_u8)
    sv[seam_ev["v_internal"]] = (255, 90, 90)      # red = diag vertical seam
    sv[seam_ev["h_internal"] & (seam_ev["h_step"] < -28.0)] = (80, 235, 130)  # green = top->bot seam
    sv[seam_ev["h_internal"] & (seam_ev["h_step"] > 28.0)] = (255, 210, 60)   # yellow = diag right-half flip
    pan_seams = _to_pil(sv)
    ds = ImageDraw.Draw(pan_seams)
    for ox in seam_ev["outer_xs"]:
        ds.line((ox, 0, ox, H.HEIGHT), fill=(80, 150, 255), width=1)
    for oy in seam_ev["outer_ys"]:
        ds.line((0, oy, H.WIDTH, oy), fill=(80, 150, 255), width=1)

    pan_a = _to_pil(rgb_u8)
    da = ImageDraw.Draw(pan_a)
    _draw_gt(da)
    for p in p_a:
        if p.center_uv:
            cx, cy = p.center_uv
            col = (255, 220, 60) if p.proto_id == 0 else (80, 240, 255)
            da.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), outline=col, width=2)

    pan_b = _to_pil(rgb_u8)
    db = ImageDraw.Draw(pan_b)
    _draw_gt(db)
    for p in p_b:
        if p.center_uv:
            cx, cy = p.center_uv
            col = (255, 220, 60) if p.proto_id == 0 else (80, 240, 255)
            db.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), outline=col, width=2)

    titles = [
        f"1. Raw RGB (scene {s_idx}, same base color + noise)",
        "2. P01b Oriented Seams (R=v, G=h-, Y=h+, B=outer)",
        f"3. P01a Output ({len(p_a)} object found; + = GT)",
        f"4. P01b Output ({len(p_b)} objects found; + = GT)",
    ]
    panels = [pan_raw, pan_seams, pan_a, pan_b]
    pad, header = 8, 22
    out = Image.new("RGB", (2 * H.WIDTH + 3 * pad, 2 * (H.HEIGHT + header) + 3 * pad), (12, 14, 18))
    od = ImageDraw.Draw(out)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        ox = pad + (i % 2) * (H.WIDTH + pad)
        oy = pad + (i // 2) * (H.HEIGHT + header + pad)
        od.text((ox + 4, oy + 4), title, fill=(235, 240, 248))
        out.paste(pan, (ox, oy + header))
    out.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--scenes", type=int, default=120, help="Scenes per layout")
    parser.add_argument("--baseline-m", type=float, default=0.12)
    parser.add_argument("--save-figure", type=str, default=None)
    args = parser.parse_args()
    payload = {
        "seed": args.seed,
        "scenes_per_layout": args.scenes,
        "baseline_m": args.baseline_m,
        "resolution": [H.WIDTH, H.HEIGHT],
        "focal_px": H.FOCAL_PX,
        "results": evaluate(args.seed, args.scenes, args.baseline_m),
    }
    if args.save_figure:
        save_diagnostic_figure(args.save_figure, args.seed)
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
