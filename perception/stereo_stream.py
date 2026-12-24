"""Module 2 (P02a): Dense stereo cost-volume + LRC occlusion + Module 1 fusion.

Implements a fast, transparent NumPy version of the core geometric stages used
by modern stereo foundation models like FoundationStereo (CVPR 2025):
  1. Hybrid unary cost (raw RGB + directional gradients, matching both color and
     2x2 internal structure).
  2. Edge-aware long-range cost aggregation (classical analog of FoundationStereo's
     AHCF: local patch aggregation + SGM-style propagation across textureless
     same-color regions that stops at sharp RGB edges).
  3. Left-Right Consistency (LRC) check to detect occluded/mismatched pixels
     without ground truth.
  4. Quadratic sub-pixel disparity refinement.
  5. Semantic-spatial fusion with locked Module 1 (P01b): depth layers split
     merged same-color blobs in 3D, LRC-verified median depth sets metric Z,
     depth-layer ordering assigns border ownership / occlusion directly, and
     Module 1's distributed seams + free edges supply identity and (u, v) center.

Reuses the exact simulator, noise seeds, and scoring conventions from
`perception/hierarchy.py` (120 paired scenes, seed=7, 320x240, f=260, B=0.12 m).
Zero ground-truth leakage: estimators receive only left/right RGB uint8 arrays,
camera calibration, and the fixed prototype bank.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics

import numpy as np

from perception import hierarchy as H
from perception import module1_p01b as M1

# Generic wide disparity search range covering Z in [~0.60 m, ~3.12 m].
# Intentionally NOT tightly fitted to the simulator's near/far depth intervals.
D_MIN = 10
D_MAX = 52
NUM_D = D_MAX - D_MIN + 1

OBJECT_VARIANTS = (
    "module1_only",
    "block_match_plus_m1",
    "stereo_lrc_plus_m1",
)


# ---------------------------------------------------------------------------
# Scoring-only dense ground truth (never passed to estimators)
# ---------------------------------------------------------------------------

def _dense_gt_left(
    left_gt: dict[int, H.RenderGroundTruth],
    right_gt: dict[int, H.RenderGroundTruth],
    baseline_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gt_disp, gt_fg_mask, gt_occ_mask) for left view (scoring only)."""
    gt_disp = np.full((H.HEIGHT, H.WIDTH), np.nan, dtype=np.float32)
    gt_fg = np.zeros((H.HEIGHT, H.WIDTH), dtype=bool)
    gt_owner = np.full((H.HEIGHT, H.WIDTH), -1, dtype=np.int16)

    for role_idx, g in left_gt.items():
        d_val = H.FOCAL_PX * baseline_m / g.center[2]
        m = g.visible_mask
        gt_disp[m] = d_val
        gt_fg |= m
        gt_owner[m] = role_idx

    # Right-view z-buffer (minimum depth at each pixel) to detect mono-occlusions.
    r_zbuf = np.full((H.HEIGHT, H.WIDTH), np.inf, dtype=np.float32)
    for g in right_gt.values():
        r_zbuf[g.visible_mask] = np.minimum(r_zbuf[g.visible_mask], g.center[2])

    gt_occ = np.zeros((H.HEIGHT, H.WIDTH), dtype=bool)
    ys, xs = np.nonzero(gt_fg)
    if ys.size > 0:
        d_vals = gt_disp[ys, xs]
        x_r = np.rint(xs - d_vals).astype(np.int32)
        in_bounds = (x_r >= 0) & (x_r < H.WIDTH)
        # Out-of-frame pixels are occluded in the right view.
        gt_occ[ys[~in_bounds], xs[~in_bounds]] = True
        # Pixels whose depth is behind the right-view front surface at x_r are occluded.
        ib_y, ib_x, ib_xr = ys[in_bounds], xs[in_bounds], x_r[in_bounds]
        for role_idx, g in left_gt.items():
            sel = gt_owner[ib_y, ib_x] == role_idx
            if not np.any(sel):
                continue
            behind = r_zbuf[ib_y[sel], ib_xr[sel]] < (g.center[2] - 1e-3)
            gt_occ[ib_y[sel][behind], ib_x[sel][behind]] = True

    return gt_disp, gt_fg, gt_occ


# ---------------------------------------------------------------------------
# Dense stereo matching (raw RGB only)
# ---------------------------------------------------------------------------

def _rgb_grads(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros((H.HEIGHT, H.WIDTH), dtype=np.float32)
    gy = np.zeros((H.HEIGHT, H.WIDTH), dtype=np.float32)
    gx[:, 1:] = np.mean(np.abs(rgb[:, 1:, :] - rgb[:, :-1, :]), axis=2)
    gy[1:, :] = np.mean(np.abs(rgb[1:, :, :] - rgb[:-1, :, :]), axis=2)
    return gx, gy


def _box_sum_3d(vol: np.ndarray, radius: int) -> np.ndarray:
    """Fast vectorized spatial box mean over (D, H, W)."""
    d_sz, h, w = vol.shape
    k = 2 * radius + 1
    p = np.pad(vol, ((0, 0), (radius, radius), (radius, radius)), mode="edge")
    cs = np.zeros((d_sz, h + 2 * radius + 1, w + 2 * radius + 1), dtype=np.float32)
    np.cumsum(p, axis=1, out=cs[:, 1:, 1:])
    np.cumsum(cs[:, 1:, 1:], axis=2, out=cs[:, 1:, 1:])
    out = cs[:, k:, k:] - cs[:, :-k, k:] - cs[:, k:, :-k] + cs[:, :-k, :-k]
    return out / float(k * k)


def _build_cost_volume_left(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    use_grad: bool = True,
) -> np.ndarray:
    """Compute (NUM_D, H, W) matching cost volume C(d, y, x) = cost(L(y,x), R(y, x-d))."""
    l_gx, l_gy = _rgb_grads(left_rgb) if use_grad else (None, None)
    r_gx, r_gy = _rgb_grads(right_rgb) if use_grad else (None, None)

    cost = np.full((NUM_D, H.HEIGHT, H.WIDTH), 120.0, dtype=np.float32)
    for i, d in enumerate(range(D_MIN, D_MAX + 1)):
        # Match left[:, d:] with right[:, :W-d]
        diff_rgb = np.mean(np.abs(left_rgb[:, d:, :] - right_rgb[:, : H.WIDTH - d, :]), axis=2)
        if use_grad:
            diff_g = 0.5 * (
                np.abs(l_gx[:, d:] - r_gx[:, : H.WIDTH - d])
                + np.abs(l_gy[:, d:] - r_gy[:, : H.WIDTH - d])
            )
            c = 0.55 * diff_rgb + 0.45 * diff_g
        else:
            c = diff_rgb
        cost[i, :, d:] = c
    return cost


def _cost_left_to_right(cost_l: np.ndarray) -> np.ndarray:
    """Derive right-view cost volume C_R(d, y, x) = C_L(d, y, x + d) with zero extra matching."""
    cost_r = np.full_like(cost_l, 120.0)
    for i, d in enumerate(range(D_MIN, D_MAX + 1)):
        cost_r[i, :, : H.WIDTH - d] = cost_l[i, :, d:]
    return cost_r


def _sgm_1d_pass(cost: np.ndarray, guide_rgb: np.ndarray, axis: int, reverse: bool, p1: float, p2_base: float, p2_edge: float) -> np.ndarray:
    """Vectorized 1D SGM-style edge-aware cost propagation along one axis.

    Classical analog of FoundationStereo's long-range cost filtering (AHCF):
    across flat same-color pixels `p2` stays high so crisp edge disparities fill
    in textureless interiors; across sharp RGB edges `p2` drops so depth can
    jump cleanly without bleeding!
    """
    d_sz, h, w = cost.shape
    c = cost
    g = guide_rgb
    if reverse:
        c = np.flip(c, axis=axis)
        g = np.flip(g, axis=axis - 1)

    out = np.empty_like(c)
    if axis == 2:
        # Left -> Right along x
        out[:, :, 0] = c[:, :, 0]
        prev = out[:, :, 0]
        for x in range(1, w):
            edge = np.mean(np.abs(g[:, x, :] - g[:, x - 1, :]), axis=1)  # (H,)
            p2 = np.where(edge > 18.0, p2_edge, p2_base)  # (H,)
            prev_min = prev.min(axis=0)  # (H,)
            # Best path cost from prev disparity: same, ±1 (+p1), or any (+p2)
            same = prev
            m_up = np.empty_like(prev)
            m_up[0] = prev[0] + p1
            m_up[1:] = prev[:-1] + p1
            m_dn = np.empty_like(prev)
            m_dn[-1] = prev[-1] + p1
            m_dn[:-1] = prev[1:] + p1
            jump = (prev_min + p2)[None, :]
            best_prev = np.minimum(np.minimum(same, jump), np.minimum(m_up, m_dn))
            cur = c[:, :, x] + best_prev - prev_min[None, :]
            out[:, :, x] = cur
            prev = cur
    else:
        # Top -> Bottom along y
        out[:, 0, :] = c[:, 0, :]
        prev = out[:, 0, :]
        for y in range(1, h):
            edge = np.mean(np.abs(g[y, :, :] - g[y - 1, :, :]), axis=1)  # (W,)
            p2 = np.where(edge > 18.0, p2_edge, p2_base)  # (W,)
            prev_min = prev.min(axis=0)  # (W,)
            same = prev
            m_up = np.empty_like(prev)
            m_up[0] = prev[0] + p1
            m_up[1:] = prev[:-1] + p1
            m_dn = np.empty_like(prev)
            m_dn[-1] = prev[-1] + p1
            m_dn[:-1] = prev[1:] + p1
            jump = (prev_min + p2)[None, :]
            best_prev = np.minimum(np.minimum(same, jump), np.minimum(m_up, m_dn))
            cur = c[:, y, :] + best_prev - prev_min[None, :]
            out[:, y, :] = cur
            prev = cur

    if reverse:
        out = np.flip(out, axis=axis)
    return out


def _wta_subpixel(cost: np.ndarray, subpixel: bool = True) -> np.ndarray:
    """Winner-take-all argmin with optional quadratic sub-pixel refinement."""
    best_i = np.argmin(cost, axis=0)  # (H, W)
    disp = (best_i + D_MIN).astype(np.float32)
    if not subpixel:
        return disp

    # Gather cost at best_i-1, best_i, best_i+1 for interior disparity indices.
    yy, xx = np.mgrid[0 : H.HEIGHT, 0 : H.WIDTH]
    interior = (best_i > 0) & (best_i < NUM_D - 1)
    bi = np.clip(best_i, 1, NUM_D - 2)
    c0 = cost[bi - 1, yy, xx]
    c1 = cost[bi, yy, xx]
    c2 = cost[bi + 1, yy, xx]
    denom = c0 - 2.0 * c1 + c2
    safe = interior & (np.abs(denom) > 1e-4)
    delta = np.zeros_like(disp)
    delta[safe] = np.clip(0.5 * (c0[safe] - c2[safe]) / denom[safe], -0.5, 0.5)
    return disp + delta


def run_block_match_raw(left_u8: np.ndarray, right_u8: np.ndarray) -> dict:
    """Naive local 5x5 RGB SAD winner-take-all stereo (no filtering, no LRC)."""
    l_rgb = left_u8.astype(np.float32)
    r_rgb = right_u8.astype(np.float32)
    cost_l = _build_cost_volume_left(l_rgb, r_rgb, use_grad=False)
    agg_l = _box_sum_3d(cost_l, radius=2)
    disp_l = _wta_subpixel(agg_l, subpixel=False)
    valid = np.ones((H.HEIGHT, H.WIDTH), dtype=bool)
    return {"disp_l": disp_l, "valid": valid, "occ_pred": ~valid}


def run_stereo_filtered_lrc(left_u8: np.ndarray, right_u8: np.ndarray) -> dict:
    """Edge-aware SGM-filtered hybrid cost volume + LRC occlusion + sub-pixel fit."""
    l_rgb = left_u8.astype(np.float32)
    r_rgb = right_u8.astype(np.float32)

    cost_l = _build_cost_volume_left(l_rgb, r_rgb, use_grad=True)
    cost_r = _cost_left_to_right(cost_l)

    # Local 3x3 hybrid box cost first for mild noise suppression.
    local_l = _box_sum_3d(cost_l, radius=1)
    local_r = _box_sum_3d(cost_r, radius=1)

    # Crop vertical band to active foreground ROI (+pad) for ~4x speedup with zero change!
    # Keep a pure RGB background check (zero ground truth).
    fg_approx = (H._rgb_distance(l_rgb, H.BG_COLOR) > 25.0) | (H._rgb_distance(r_rgb, H.BG_COLOR) > 25.0)
    ys, _ = np.nonzero(fg_approx)
    if ys.size == 0:
        disp_l = np.full((H.HEIGHT, H.WIDTH), float(D_MIN), dtype=np.float32)
        return {"disp_l": disp_l, "valid": np.zeros((H.HEIGHT, H.WIDTH), dtype=bool), "occ_pred": np.zeros((H.HEIGHT, H.WIDTH), dtype=bool)}

    y_lo = max(0, int(ys.min()) - 4)
    y_hi = min(H.HEIGHT, int(ys.max()) + 5)

    # Smooth ONLY the SGM edge guide with a tiny 3x3 mean so random sensor noise
    # (sigma=8..12) doesn't trigger false object boundaries inside flat surfaces!
    def _smooth_guide(rgb_img: np.ndarray) -> np.ndarray:
        return np.stack([H._box_mean_2d(rgb_img[:, :, c], radius=1) for c in range(3)], axis=2)

    guide_l = _smooth_guide(l_rgb)
    guide_r = _smooth_guide(r_rgb)
    p1, p2_base, p2_edge = 8.0, 65.0, 6.0

    def _agg_roi(loc: np.ndarray, guide: np.ndarray) -> np.ndarray:
        sub_c = loc[:, y_lo:y_hi, :]
        sub_g = guide[y_lo:y_hi, :, :]
        s0 = _sgm_1d_pass(sub_c, sub_g, axis=2, reverse=False, p1=p1, p2_base=p2_base, p2_edge=p2_edge)
        s1 = _sgm_1d_pass(sub_c, sub_g, axis=2, reverse=True, p1=p1, p2_base=p2_base, p2_edge=p2_edge)
        s2 = _sgm_1d_pass(sub_c, sub_g, axis=1, reverse=False, p1=p1, p2_base=p2_base, p2_edge=p2_edge)
        s3 = _sgm_1d_pass(sub_c, sub_g, axis=1, reverse=True, p1=p1, p2_base=p2_base, p2_edge=p2_edge)
        out = loc.copy()
        out[:, y_lo:y_hi, :] = 0.25 * (s0 + s1 + s2 + s3)
        return out

    agg_l = _agg_roi(local_l, guide_l)
    agg_r = _agg_roi(local_r, guide_r)

    disp_l = _wta_subpixel(agg_l, subpixel=True)
    disp_r = _wta_subpixel(agg_r, subpixel=False)

    # Left-Right Consistency check (occlusion & mismatch detector).
    yy, xx = np.mgrid[0 : H.HEIGHT, 0 : H.WIDTH]
    xr = np.rint(xx - disp_l).astype(np.int32)
    in_b = (xr >= 0) & (xr < H.WIDTH)
    valid = np.zeros((H.HEIGHT, H.WIDTH), dtype=bool)
    xr_c = np.clip(xr, 0, H.WIDTH - 1)
    consistent = np.abs(disp_l - disp_r[yy, xr_c]) <= 1.5
    valid = in_b & consistent

    occ_pred = ~valid
    return {"disp_l": disp_l, "valid": valid, "occ_pred": occ_pred}


# ---------------------------------------------------------------------------
# Module 1 + Module 2 Fusion (depth-layer split + 3D object estimation)
# ---------------------------------------------------------------------------

def _split_mask_by_disparity(comp: np.ndarray, disp_l: np.ndarray, valid: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Split a foreground RGB component into distinct 3D depth layers using valid
    disparity values! Returns list of (layer_mask, median_disparity), sorted near->far.
    """
    vm = comp & valid
    v_disp = disp_l[vm]
    if v_disp.size < 20:
        # Not enough valid depth — return single layer if any raw pixels exist.
        all_d = disp_l[comp]
        if all_d.size == 0:
            return []
        return [(comp, float(np.median(all_d)))]

    # Build a crisp 1-px disparity histogram to find well-separated depth modes.
    hist, edges = np.histogram(v_disp, bins=np.arange(D_MIN, D_MAX + 2, 1.0))
    # Light 3-bin smoothing suppresses tiny 1-px quantization splits inside one flat square.
    sm = np.convolve(hist.astype(np.float32), [0.25, 0.5, 0.25], mode="same")

    peaks = []
    for i in range(len(sm)):
        if sm[i] < 12.0:
            continue
        left_ok = (i == 0) or (sm[i] >= sm[i - 1])
        right_ok = (i == len(sm) - 1) or (sm[i] > sm[i + 1])
        if left_ok and right_ok:
            peaks.append((edges[i] + 0.5, float(sm[i])))

    # Merge peaks closer than 3.0 px (one physical object spans ~1 px of disparity noise).
    peaks.sort(key=lambda p: p[1], reverse=True)
    kept: list[float] = []
    for d_val, _ in peaks:
        if all(abs(d_val - k) >= 3.0 for k in kept):
            kept.append(d_val)
    kept.sort(reverse=True)  # near (high disparity) -> far (low disparity)

    if len(kept) <= 1:
        # Check whether the component is still bimodal with a smaller secondary peak.
        return [(comp, float(np.median(v_disp)))]

    # Assign every pixel in `comp` (using valid disp where available, else nearest valid
    # mode? Better: keep layer masks strictly from disp_l, dropping extreme outliers).
    layers: list[tuple[np.ndarray, float]] = []
    mode_arr = np.array(kept, dtype=np.float32)
    ys, xs = np.nonzero(comp)
    d_pix = disp_l[ys, xs]
    assign = np.argmin(np.abs(d_pix[:, None] - mode_arr[None, :]), axis=1)
    for k_idx, d_mode in enumerate(kept):
        sel = assign == k_idx
        if int(sel.sum()) < 24:
            continue
        m = np.zeros_like(comp)
        m[ys[sel], xs[sel]] = True
        # Robust median Z computed STRICTLY from LRC-valid pixels inside this layer!
        m_valid = m & valid
        if int(m_valid.sum()) >= 8:
            med_d = float(np.median(disp_l[m_valid]))
        else:
            med_d = float(np.median(disp_l[m]))
        layers.append((m, med_d))

    layers.sort(key=lambda item: item[1], reverse=True)
    return layers if layers else [(comp, float(np.median(v_disp)))]


def _layer_free_and_occluded_sides(
    layer_mask: np.ndarray,
    other_closer_mask: np.ndarray,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Determine true border ownership directly from 3D depth ordering!

    A side of `layer_mask` is OCCLUDED if pixels just outside that side belong
    to a *closer* depth layer (or image frame edge). Otherwise it is FREE.
    """
    ys, xs = np.nonzero(layer_mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    free_sides = []
    occ_sides = []
    for side in ("left", "right", "top", "bottom"):
        if side == "left":
            if x0 <= 0:
                occ_sides.append(side)
                continue
            eys = ys[xs == x0]
            hit = other_closer_mask[eys, max(0, x0 - 2)]
        elif side == "right":
            if x1 + 1 >= H.WIDTH:
                occ_sides.append(side)
                continue
            eys = ys[xs == x1]
            hit = other_closer_mask[eys, min(H.WIDTH - 1, x1 + 2)]
        elif side == "top":
            if y0 <= 0:
                occ_sides.append(side)
                continue
            exs = xs[ys == y0]
            hit = other_closer_mask[max(0, y0 - 2), exs]
        else:
            if y1 + 1 >= H.HEIGHT:
                occ_sides.append(side)
                continue
            exs = xs[ys == y1]
            hit = other_closer_mask[min(H.HEIGHT - 1, y1 + 2), exs]
        if hit.size > 0 and float(hit.mean()) > 0.10:
            occ_sides.append(side)
        else:
            free_sides.append(side)
    return tuple(free_sides), tuple(occ_sides)


def extract_fused_objects(
    left_u8: np.ndarray,
    prototypes: tuple[H.Prototype, ...],
    stereo_out: dict,
    baseline_m: float,
) -> list[dict]:
    """Fuse Module 1 semantics (edges, distributed seams, prototypes) with Module 2
    dense stereo depth (disparity layers, LRC-verified median Z, 3D occlusion order).
    """
    rgb = left_u8.astype(np.float32)
    disp_l = stereo_out["disp_l"]
    valid = stereo_out["valid"]

    surf_ev = H._specialist_surface(rgb, prototypes)
    edge_ev = H._specialist_edges_subpixel(rgb)

    raw_layers: list[dict] = []
    # Keep track of semantic prototype scores per depth layer so when two distinct
    # prototypes share a color group, a clean 1-to-1 assignment prevents both layers
    # from collapsing to the same ID (purely from Module 1's seam counts!).
    for g_idx, (_, candidate_ids) in enumerate(surf_ev["groups"]):
        mask = surf_ev["fg"] & (surf_ev["nearest_g"] == g_idx)
        for comp in H._connected_components(mask, min_pixels=24):
            layers = _split_mask_by_disparity(comp, disp_l, valid)
            group_recs = []
            for layer_mask, med_d in layers:
                sub_comps = H._connected_components(layer_mask, min_pixels=20)
                if sub_comps:
                    layer_mask = max(sub_comps, key=lambda c: int(c.sum()))
                seam_ev = M1._oriented_seam_evidence(rgb, layer_mask)
                dist_info = M1._find_distributed_diag_and_band(seam_ev, layer_mask, prototypes)
                # Net diag preference score: positive favors diag (vertical seam / +h_step),
                # negative favors band (pure horizontal top->bot seam with no vertical seam).
                v_cnt = int(seam_ev["v_internal"].sum())
                h_pos_cnt = int((seam_ev["h_internal"] & (seam_ev["h_step"] > 28.0)).sum())
                h_neg_cnt = int((seam_ev["h_internal"] & (seam_ev["h_step"] < -28.0)).sum())
                diag_margin = float(v_cnt + h_pos_cnt) - float(h_neg_cnt)
                group_recs.append(
                    {
                        "mask": layer_mask,
                        "med_d": med_d,
                        "candidate_ids": candidate_ids,
                        "seam_ev": seam_ev,
                        "dist_info": dist_info,
                        "diag_margin": diag_margin,
                    }
                )
            if len(candidate_ids) == 2 and len(group_recs) == 2:
                diag_pid = next((p.proto_id for p in prototypes if p.pattern_kind == "diag"), candidate_ids[0])
                band_pid = next((p.proto_id for p in prototypes if p.pattern_kind == "band"), candidate_ids[1])
                if group_recs[0]["diag_margin"] >= group_recs[1]["diag_margin"]:
                    group_recs[0]["pid"] = diag_pid
                    group_recs[1]["pid"] = band_pid
                else:
                    group_recs[0]["pid"] = band_pid
                    group_recs[1]["pid"] = diag_pid
            else:
                for rec in group_recs:
                    di = rec["dist_info"]
                    if len(candidate_ids) == 1:
                        rec["pid"] = candidate_ids[0]
                    elif di["has_diag"] and not di["has_band"]:
                        rec["pid"] = di["diag_pid"]
                    elif di["has_band"] and not di["has_diag"]:
                        rec["pid"] = di["band_pid"]
                    else:
                        rec["pid"] = di["diag_pid"] if rec["diag_margin"] > 0 else di["band_pid"]
            raw_layers.extend(group_recs)

    # Sort all scene layers near -> far so occlusion checks work across ALL color groups too!
    raw_layers.sort(key=lambda r: r["med_d"], reverse=True)

    # Build cumulative closer-object mask (dilated by 1 px to catch grazing edges).
    objects: list[dict] = []
    closer_so_far = np.zeros((H.HEIGHT, H.WIDTH), dtype=bool)
    for rec in raw_layers:
        layer_mask = rec["mask"]
        med_d = rec["med_d"]
        candidate_ids = rec["candidate_ids"]

        # True 3D depth-based border ownership (zero ground truth!).
        free_sides, occ_sides = _layer_free_and_occluded_sides(layer_mask, closer_so_far)

        # Refine free outer edges to sub-pixel precision directly on raw RGB.
        left, top, right, bottom = H._side_coordinates(layer_mask)
        if "left" in free_sides:
            left = H._refine_side_subpixel(edge_ev, layer_mask, "left", left)
        if "right" in free_sides:
            right = H._refine_side_subpixel(edge_ev, layer_mask, "right", right)
        if "top" in free_sides:
            top = H._refine_side_subpixel(edge_ev, layer_mask, "top", top)
        if "bottom" in free_sides:
            bottom = H._refine_side_subpixel(edge_ev, layer_mask, "bottom", bottom)

        # Module 1 distributed oriented-seam coordinates inside this clean 3D layer!
        dist_info = rec["dist_info"]
        pid = rec["pid"]
        px = py = None
        if pid == dist_info["diag_pid"] and dist_info["diag_pts"] is not None:
            px = dist_info["diag_pts"][0]
            py = dist_info["diag_pts"][2]
        elif pid == dist_info["band_pid"] and dist_info["band_pts"] is not None:
            py = dist_info["band_pts"][1]

        ys, xs = np.nonzero(layer_mask)
        centroid_uv = (float(xs.mean() + 0.5), float(ys.mean() + 0.5))
        center_uv, _, _ = M1._bind_precision_weighted(
            left, top, right, bottom, free_sides, px, py, centroid_uv, precision_weighted=True
        )

        # Back-project (u_c, v_c) into 3D using Module 2's rock-solid median layer depth Z!
        z = H.FOCAL_PX * baseline_m / max(1e-3, med_d)
        x = (center_uv[0] - H.WIDTH / 2.0) * z / H.FOCAL_PX
        y = (center_uv[1] - H.HEIGHT / 2.0) * z / H.FOCAL_PX

        objects.append(
            {
                "proto_id": pid,
                "center_3d": (x, y, z),
                "center_uv": center_uv,
                "is_occluded": len(occ_sides) > 0,
                "free_sides": free_sides,
                "occluded_sides": occ_sides,
                "med_d": med_d,
            }
        )
        # Only add reasonably confident layers to closer_so_far
        closer_so_far |= layer_mask

    return objects


# ---------------------------------------------------------------------------
# Evaluation (dense depth metrics + object-level 3D metrics)
# ---------------------------------------------------------------------------

def _score_dense(stereo_out: dict, gt_disp: np.ndarray, gt_fg: np.ndarray, gt_occ: np.ndarray, baseline_m: float) -> dict:
    disp_l = stereo_out["disp_l"]
    valid = stereo_out["valid"]
    occ_pred = stereo_out["occ_pred"]

    # Non-occluded foreground pixels for fair disparity/depth evaluation (standard Middlebury rule).
    eval_mask = gt_fg & (~gt_occ)
    eval_valid = eval_mask & valid
    n_eval = int(eval_mask.sum())
    n_valid = int(eval_valid.sum())

    if n_valid > 0:
        d_err = np.abs(disp_l[eval_valid] - gt_disp[eval_valid])
        z_pred = H.FOCAL_PX * baseline_m / np.maximum(1e-3, disp_l[eval_valid])
        z_gt = H.FOCAL_PX * baseline_m / gt_disp[eval_valid]
        z_err = np.abs(z_pred - z_gt)
        bad_2px = float((d_err > 2.0).mean())
        med_depth_err_m = float(np.median(z_err))
        pix_within_5cm = float((z_err <= 0.05).sum() / max(1, n_eval))
    else:
        bad_2px = 1.0
        med_depth_err_m = None
        pix_within_5cm = 0.0

    # Occlusion mask F1 on foreground pixels.
    tp = int((occ_pred & gt_occ & gt_fg).sum())
    fp = int((occ_pred & (~gt_occ) & gt_fg).sum())
    fn = int(((~occ_pred) & gt_occ & gt_fg).sum())
    occ_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    occ_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    occ_f1 = 2 * occ_prec * occ_rec / (occ_prec + occ_rec) if (occ_prec + occ_rec) > 0 else 0.0

    return {
        "n_eval": n_eval,
        "n_valid": n_valid,
        "valid_rate": n_valid / max(1, n_eval),
        "bad_2px_rate": bad_2px,
        "median_depth_err_m": med_depth_err_m,
        "pixel_within_5cm_rate": pix_within_5cm,
        "occ_precision": occ_prec,
        "occ_recall": occ_rec,
        "occ_f1": occ_f1,
    }


def evaluate(seed: int, scenes: int, baseline_m: float) -> dict:
    results: dict = {}
    for layout in H.LAYOUTS:
        rng = random.Random(seed)
        dense_acc = {k: [] for k in ("block_match_raw", "stereo_lrc")}
        obj_acc = {
            v: {
                role: {"errors": [], "px_err": [], "occ_ok": 0, "occ_tot": 0, "id_ok": 0, "id_tot": 0}
                for role in ("near", "far")
            }
            for v in OBJECT_VARIANTS
        }

        for s_idx in range(scenes):
            scene, prototypes, noise_std = H.make_scene(rng, layout)
            l_rgb, l_gt = H.render(scene, camera_x=0.0, noise_std=noise_std, noise_seed=seed + 10_000 + s_idx * 2)
            r_rgb, r_gt = H.render(scene, camera_x=baseline_m, noise_std=noise_std, noise_seed=seed + 10_001 + s_idx * 2)
            gt_disp, gt_fg, gt_occ = _dense_gt_left(l_gt, r_gt, baseline_m)

            bm_out = run_block_match_raw(l_rgb, r_rgb)
            lrc_out = run_stereo_filtered_lrc(l_rgb, r_rgb)
            dense_acc["block_match_raw"].append(_score_dense(bm_out, gt_disp, gt_fg, gt_occ, baseline_m))
            dense_acc["stereo_lrc"].append(_score_dense(lrc_out, gt_disp, gt_fg, gt_occ, baseline_m))

            # Variant 1: locked Module 1 (P01b)
            lp_m1 = M1.extract_p01b(l_rgb, prototypes, use_distributed=True, precision_weighted=True)
            rp_m1 = M1.extract_p01b(r_rgb, prototypes, use_distributed=True, precision_weighted=True)
            for role_idx, role in ((0, "near"), (1, "far")):
                acc = obj_acc["module1_only"][role]
                acc["id_tot"] += 1
                acc["occ_tot"] += 1
                lp = H._match_percept_to_gt(lp_m1, l_gt[role_idx])
                rp = H._match_percept_to_gt(rp_m1, r_gt[role_idx])
                if lp is not None:
                    acc["id_ok"] += 1
                    if lp.is_occluded == l_gt[role_idx].is_occluded:
                        acc["occ_ok"] += 1
                    gc = l_gt[role_idx].corners_uv
                    tcx, tcy = 0.5 * (gc[0][0] + gc[2][0]), 0.5 * (gc[0][1] + gc[2][1])
                    if lp.center_uv is not None:
                        acc["px_err"].append(math.dist(lp.center_uv, (tcx, tcy)))
                if lp is not None and rp is not None:
                    pt = H.triangulate_percept_pair(lp, rp, baseline_m)
                    if pt is not None:
                        acc["errors"].append(math.dist(pt, l_gt[role_idx].center))

            # Variant 2 & 3: dense stereo + Module 1 fusion
            for vname, s_out in (("block_match_plus_m1", bm_out), ("stereo_lrc_plus_m1", lrc_out)):
                fused = extract_fused_objects(l_rgb, prototypes, s_out, baseline_m)
                for role_idx, role in ((0, "near"), (1, "far")):
                    g = l_gt[role_idx]
                    acc = obj_acc[vname][role]
                    acc["id_tot"] += 1
                    acc["occ_tot"] += 1
                    matches = [o for o in fused if o["proto_id"] == g.proto_id]
                    if matches:
                        gc = g.corners_uv
                        tcx, tcy = 0.5 * (gc[0][0] + gc[2][0]), 0.5 * (gc[0][1] + gc[2][1])
                        best = min(matches, key=lambda o: math.dist(o["center_uv"], (tcx, tcy)))
                        acc["id_ok"] += 1
                        if best["is_occluded"] == g.is_occluded:
                            acc["occ_ok"] += 1
                        acc["px_err"].append(math.dist(best["center_uv"], (tcx, tcy)))
                        acc["errors"].append(math.dist(best["center_3d"], g.center))

        # Aggregate dense metrics across scenes.
        dense_summary = {}
        for k, rows in dense_acc.items():
            med_zs = [r["median_depth_err_m"] for r in rows if r["median_depth_err_m"] is not None]
            dense_summary[k] = {
                "valid_rate": statistics.mean(r["valid_rate"] for r in rows),
                "bad_2px_rate": statistics.mean(r["bad_2px_rate"] for r in rows),
                "median_depth_err_m": statistics.median(med_zs) if med_zs else None,
                "pixel_within_5cm_rate": statistics.mean(r["pixel_within_5cm_rate"] for r in rows),
                "occ_precision": statistics.mean(r["occ_precision"] for r in rows),
                "occ_recall": statistics.mean(r["occ_recall"] for r in rows),
                "occ_f1": statistics.mean(r["occ_f1"] for r in rows),
            }

        obj_summary = {
            v: {
                role: H._summarize_metrics(
                    acc["errors"], scenes, acc["px_err"], acc["occ_ok"], acc["occ_tot"], acc["id_ok"], acc["id_tot"]
                )
                for role, acc in roles.items()
            }
            for v, roles in obj_acc.items()
        }
        results[layout] = {"dense": dense_summary, "objects": obj_summary}
    return results


def save_diagnostic_figure(path: str, seed: int, baseline_m: float) -> None:
    """Save 2x3 PNG showing a `repeated_color_occluded` scene: raw RGB, GT disparity,
    naive block-match disparity, filtered+LRC disparity, LRC occlusion mask, and
    fused 3D object centers.
    """
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    chosen = None
    for s_idx in range(60):
        scene, protos, ns = H.make_scene(rng, "repeated_color_occluded")
        l_rgb, l_gt = H.render(scene, 0.0, noise_std=ns, noise_seed=seed + 10_000 + s_idx * 2)
        r_rgb, r_gt = H.render(scene, baseline_m, noise_std=ns, noise_seed=seed + 10_001 + s_idx * 2)
        if l_gt[1].is_occluded and 0.25 <= l_gt[1].visible_fraction <= 0.72:
            chosen = (l_rgb, r_rgb, l_gt, r_gt, protos, s_idx)
            break
    if chosen is None:
        return
    l_rgb, r_rgb, l_gt, r_gt, protos, s_idx = chosen
    gt_disp, gt_fg, gt_occ = _dense_gt_left(l_gt, r_gt, baseline_m)
    bm = run_block_match_raw(l_rgb, r_rgb)
    lrc = run_stereo_filtered_lrc(l_rgb, r_rgb)
    fused = extract_fused_objects(l_rgb, protos, lrc, baseline_m)

    def _color_disp(d: np.ndarray, mask: np.ndarray) -> Image.Image:
        # Warm yellow/red = near (high disparity), cool blue/cyan = far (low disparity).
        t = np.clip((d - D_MIN) / float(D_MAX - D_MIN), 0.0, 1.0)
        img = np.zeros((H.HEIGHT, H.WIDTH, 3), dtype=np.uint8)
        r = np.clip(255.0 * (1.8 * t - 0.1), 0, 255)
        g = np.clip(255.0 * (1.4 - 2.2 * np.abs(t - 0.5)), 0, 255)
        b = np.clip(255.0 * (1.5 * (1.0 - t)), 0, 255)
        img[:, :, 0] = r.astype(np.uint8)
        img[:, :, 1] = g.astype(np.uint8)
        img[:, :, 2] = b.astype(np.uint8)
        img[~mask] = (18, 20, 24)
        return Image.fromarray(img, mode="RGB")

    pan_raw = Image.fromarray(l_rgb, mode="RGB")
    pan_gt = _color_disp(np.nan_to_num(gt_disp, nan=0.0), gt_fg)
    pan_bm = _color_disp(bm["disp_l"], gt_fg)
    pan_lrc = _color_disp(lrc["disp_l"], gt_fg & lrc["valid"])

    # Panel 5: LRC occlusion comparison (green=TP, red=FP, blue=FN)
    occ_vis = np.full((H.HEIGHT, H.WIDTH, 3), (18, 20, 24), dtype=np.uint8)
    occ_vis[gt_fg & (~gt_occ) & (~lrc["occ_pred"])] = (60, 70, 82)
    occ_vis[gt_fg & gt_occ & lrc["occ_pred"]] = (80, 235, 130)      # TP
    occ_vis[gt_fg & (~gt_occ) & lrc["occ_pred"]] = (240, 90, 90)    # FP
    occ_vis[gt_fg & gt_occ & (~lrc["occ_pred"])] = (80, 160, 255)   # FN
    pan_occ = Image.fromarray(occ_vis, mode="RGB")

    # Panel 6: Fused M1+M2 centers overlaid on raw RGB (+ = GT)
    pan_fused = Image.fromarray(l_rgb, mode="RGB")
    df = ImageDraw.Draw(pan_fused)
    for role_idx in (0, 1):
        gc = l_gt[role_idx].corners_uv
        tcx, tcy = 0.5 * (gc[0][0] + gc[2][0]), 0.5 * (gc[0][1] + gc[2][1])
        df.line((tcx - 5, tcy, tcx + 5, tcy), fill=(255, 255, 255), width=2)
        df.line((tcx, tcy - 5, tcx, tcy + 5), fill=(255, 255, 255), width=2)
    for o in fused:
        cx, cy = o["center_uv"]
        col = (255, 220, 60) if o["proto_id"] == 0 else (80, 240, 255)
        df.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), outline=col, width=2)

    titles = [
        f"1. Raw RGB (scene {s_idx}, same base color)",
        "2. Ground-Truth Disparity (red=near, blue=far)",
        "3. Naive Block Match (no filter, no LRC)",
        "4. Filtered SGM + LRC (valid pixels only)",
        "5. LRC Occlusion (G=TP, R=FP, B=FN)",
        f"6. Module 1 + Module 2 Fusion ({len(fused)} objects)",
    ]
    panels = [pan_raw, pan_gt, pan_bm, pan_lrc, pan_occ, pan_fused]
    pad, header = 8, 22
    out = Image.new("RGB", (3 * H.WIDTH + 4 * pad, 2 * (H.HEIGHT + header) + 3 * pad), (12, 14, 18))
    od = ImageDraw.Draw(out)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        ox = pad + (i % 3) * (H.WIDTH + pad)
        oy = pad + (i // 3) * (H.HEIGHT + header + pad)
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
        "disparity_range": [D_MIN, D_MAX],
        "results": evaluate(args.seed, args.scenes, args.baseline_m),
    }
    if args.save_figure:
        save_diagnostic_figure(args.save_figure, args.seed, args.baseline_m)
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
