"""Byrne, Becker & Burgess (2007) Neural Ego <-> Allo Spatial Architecture.

Incremental, experimentally verified implementation of the spatial memory and
imagery circuit from:
  Byrne, P., Becker, S., & Burgess, N. (2007). "Remembering the Past and
  Imagining the Future: A Neural Model of Spatial Memory and Imagery."
  Psychological Review, 114(2), 340-375.

Built strictly step by step so every added neural mechanism is benchmarked
against the previous stage:
  - Step 1 (this file):
      1. Parietal Window (PW): egocentric polar neural sheet (r, theta_ego).
      2. Retrosplenial Cortex (RSC): head-direction-modulated gain-field
         transformation rotating PW <-> BVCs bidirectionally (bottom-up write
         and top-down recall).
      3. Boundary Vector Cells (BVCs): allocentric polar neural sheet
         (r, phi_allo) that accumulates persistent 360-degree boundary geometry
         across head turns with FOV-gated updates.
  - Step 2 (next): Head Direction (HD) ring attractor + visual anchoring.
  - Step 3 (next): CA3 recurrent place-cell attractor + PR object identity.
  - Step 4 (next): Translational velocity gating + top-down mental navigation.
  - Step 5 (next): Closed-loop MuJoCo active vision & action.

Angle convention (consistent across all modules):
  - Egocentric angle `theta_ego` in [-pi, pi):
      0 = straight ahead (+forward), +pi/2 = right (+right), -pi/2 = left.
  - Allocentric compass angle `phi_allo` in [-pi, pi):
      0 = World North (+Y_w), +pi/2 = World East (+X_w), -pi/2 = World West (-X_w).
  - Head direction `hd_rad` in [-pi, pi) (clockwise from +Y_w):
      0 = facing North (+Y_w), +pi/2 = facing East (+X_w), -pi/2 = facing West (-X_w).
      Note: CameraPose.yaw_rad uses counter-clockwise yaw from +Y_w, so
            `hd_rad = -pose.yaw_rad`.
  - Exact coordinate identity implemented by RSC:
      phi_allo = wrap_pi(theta_ego + hd_rad)
      theta_ego = wrap_pi(phi_allo - hd_rad)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wrap_pi(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class PolarGridSpec:
    """Shared polar receptive-field geometry for PW (egocentric) and BVCs (allocentric)."""

    n_r: int = 24
    n_ang: int = 36
    r_min_m: float = 0.15
    r_max_m: float = 1.35
    sigma_r_m: float = 0.030
    sigma_ang_deg: float = 5.0
    fov_deg: float = 56.0

    @property
    def r_centers(self) -> np.ndarray:
        """Radial tuning centers in meters, shape (n_r,)."""
        return np.linspace(self.r_min_m, self.r_max_m, self.n_r, dtype=np.float32)

    @property
    def ang_centers(self) -> np.ndarray:
        """Angular tuning centers in radians [-pi, pi), shape (n_ang,)."""
        # Uniform grid spanning [-pi, pi) with step 2*pi / n_ang
        return np.linspace(-math.pi, math.pi, self.n_ang, endpoint=False, dtype=np.float32)

    @property
    def d_ang_rad(self) -> float:
        return 2.0 * math.pi / self.n_ang

    @property
    def sigma_ang_rad(self) -> float:
        return math.radians(self.sigma_ang_deg)

    @property
    def half_fov_rad(self) -> float:
        return math.radians(self.fov_deg * 0.5)


class ParietalWindow:
    """Egocentric spatial sheet (PW): encodes boundaries/objects around the agent.

    Each neuron (i, j) has a 2D polar Gaussian receptive field centered at
    distance r_i and egocentric bearing theta_j (0 = straight ahead, + = right).
    """

    def __init__(self, spec: PolarGridSpec | None = None):
        self.spec = spec or PolarGridSpec()
        self.r_grid = self.spec.r_centers[:, None]       # (n_r, 1)
        self.ang_grid = self.spec.ang_centers[None, :]   # (1, n_ang)
        self.activity = np.zeros((self.spec.n_r, self.spec.n_ang), dtype=np.float32)
        # Precompute horizontal FOV mask: neurons inside the stereo camera's view cone
        self.fov_mask = (np.abs(self.spec.ang_centers) <= self.spec.half_fov_rad).astype(np.float32)

    def encode_egocentric_points(
        self,
        pts_ego_xy: np.ndarray,
        synaptic_thresh: float = 18.0,
        sat_scale: float = 28.0,
    ) -> np.ndarray:
        """Drive PW bottom-up from egocentric 2D points (right_m, forward_m).

        Uses perspective-compensated synaptic summation + firing threshold:
          - Each stereo point at distance r is weighted by (r / 0.7)^2 to cancel
            pinhole foreshortening (area in pixels scales as 1 / r^2).
          - Isolated single-pixel stereo outliers stay sub-threshold (0.0),
            while coherent physical wall surfaces saturate cleanly near 1.0:
              I_ij = sum_p w(r_p) * G_r(r_p; r_i) * G_theta(theta_p; theta_j)
              A_ij = tanh(max(0, I_ij - synaptic_thresh) / sat_scale)
        """
        n_r, n_ang = self.spec.n_r, self.spec.n_ang
        if pts_ego_xy is None or len(pts_ego_xy) == 0:
            self.activity = np.zeros((n_r, n_ang), dtype=np.float32)
            return self.activity.copy()

        pts = np.asarray(pts_ego_xy, dtype=np.float32)
        right = pts[:, 0]
        fwd = pts[:, 1]
        r = np.hypot(right, fwd)
        theta = np.arctan2(right, fwd)  # 0 = ahead, +pi/2 = right, -pi/2 = left

        # Filter points outside the polar window's radial span
        valid = (r >= self.spec.r_min_m - 2.0 * self.spec.sigma_r_m) & (
            r <= self.spec.r_max_m + 2.0 * self.spec.sigma_r_m
        )
        if not np.any(valid):
            self.activity = np.zeros((n_r, n_ang), dtype=np.float32)
            return self.activity.copy()

        r = r[valid]
        theta = theta[valid]

        # Scale threshold proportionally if we stride-subsample dense clouds
        stride = 1
        if r.size > 4000:
            stride = max(1, r.size // 4000)
            r = r[::stride]
            theta = theta[::stride]

        # Perspective-area compensation: pinhole pixel count scales as 1 / r^2
        w_persp = ((r / 0.70) ** 2).astype(np.float32)  # (N,)

        # Separable Gaussian receptive fields -> single BLAS matmul
        inv_2sr2 = 0.5 / (self.spec.sigma_r_m ** 2)
        inv_2st2 = 0.5 / (self.spec.sigma_ang_rad ** 2)

        g_r = np.exp(-((r[:, None] - self.spec.r_centers[None, :]) ** 2) * inv_2sr2)
        d_ang = wrap_pi(theta[:, None] - self.spec.ang_centers[None, :])
        g_ang = np.exp(-(d_ang ** 2) * inv_2st2)

        syn_input = ((g_r * w_persp[:, None]).T @ g_ang) * float(stride)
        act = np.tanh(np.maximum(0.0, syn_input - synaptic_thresh) / sat_scale)

        self.activity = act.astype(np.float32)
        return self.activity.copy()

    def set_topdown(self, topdown_activity: np.ndarray) -> np.ndarray:
        """Set PW activity from top-down RSC recall (e.g., mental imagery)."""
        self.activity = np.clip(topdown_activity, 0.0, 1.0).astype(np.float32)
        return self.activity.copy()


class HeadDirectionPopulation:
    """Head Direction (HD) tuning vector over compass angles [-pi, pi).

    In Step 1, this encodes a given head direction `hd_rad` as a normalized
    circular Gaussian bump over `n_hd = n_ang` neurons.
    In Step 2, this exact population vector will be driven dynamically by a
    recurrent HD Ring Attractor integrating noisy head-rotation velocity!
    """

    def __init__(self, spec: PolarGridSpec | None = None, sigma_hd_deg: float = 4.5):
        self.spec = spec or PolarGridSpec()
        self.preferred_hd = self.spec.ang_centers.copy()  # (n_ang,)
        self.sigma_hd_rad = math.radians(sigma_hd_deg)
        self.activity = np.zeros(self.spec.n_ang, dtype=np.float32)
        self.encode(0.0)

    def encode(self, hd_rad: float) -> np.ndarray:
        """Compute normalized HD bump centered at `hd_rad` (sum = 1.0)."""
        d = wrap_pi(self.preferred_hd - float(hd_rad))
        bump = np.exp(-0.5 * (d / self.sigma_hd_rad) ** 2).astype(np.float32)
        s = float(bump.sum())
        self.activity = bump / s if s > 1e-8 else bump
        return self.activity.copy()

    def decode_angle(self) -> float:
        """Circular population-vector readout of current head direction in radians."""
        sin_m = float(np.sum(self.activity * np.sin(self.preferred_hd)))
        cos_m = float(np.sum(self.activity * np.cos(self.preferred_hd)))
        return math.atan2(sin_m, cos_m)


class RetrosplenialTransform:
    """Retrosplenial Cortex (RSC): head-direction-modulated gain-field circuit.

    Implements the bidirectional BBB (2007) transformation between egocentric
    PW (r, theta_ego) and allocentric BVCs (r, phi_allo) via `n_ang` head-
    direction sub-layers:
      - Bottom-up (PW -> BVCs):  phi_allo  = theta_ego + psi_h
      - Top-down  (BVCs -> PW):  theta_ego = phi_allo  - psi_h
    Each sub-layer h is multiplicatively gated by HD neuron activity A_HD[h].

    Notice that with our uniform circular grid centered at [-pi, pi):
      ang[k] = -pi + k * d_ang.
      For any index shift s = h - zero_idx, rolling along the angular axis by
      +s shifts angle by +psi_h (bottom-up), and rolling by -s shifts by -psi_h
      (top-down). Thus RSC is a linear gain-field superposition of circular
      permutation matrices weighted by A_HD!
    """

    def __init__(self, spec: PolarGridSpec | None = None):
        self.spec = spec or PolarGridSpec()
        self.n_ang = self.spec.n_ang
        # Index corresponding to angle 0.0 (straight ahead / World North)
        self.zero_idx = int(np.argmin(np.abs(self.spec.ang_centers)))

        # Precompute exact shift-index lookup tables for fast vectorized gain-field transform:
        # For bottom-up: bvc_ang[k] gets pw_ang[(k - shift_h) % n_ang]
        # For top-down:  pw_ang[j]  gets bvc_ang[(j + shift_h) % n_ang]
        shifts = np.arange(self.n_ang, dtype=np.int32) - self.zero_idx  # (n_h,)
        idx = np.arange(self.n_ang, dtype=np.int32)
        self._bu_src = (idx[None, :] - shifts[:, None]) % self.n_ang   # (n_h, n_ang)
        self._td_src = (idx[None, :] + shifts[:, None]) % self.n_ang   # (n_h, n_ang)

    def ego_to_allo(self, pw_activity: np.ndarray, hd_activity: np.ndarray) -> np.ndarray:
        """Bottom-up RSC: rotate egocentric PW (n_r, n_ang) -> allocentric BVC drive."""
        # pw_activity[:, self._bu_src] has shape (n_r, n_h, n_ang)
        # Contract over h with hd_activity (n_h,) -> (n_r, n_ang)
        rotated_layers = pw_activity[:, self._bu_src]  # (n_r, n_h, n_ang)
        return np.tensordot(rotated_layers, hd_activity, axes=([1], [0])).astype(np.float32)

    def allo_to_ego(self, bvc_activity: np.ndarray, hd_activity: np.ndarray) -> np.ndarray:
        """Top-down RSC: rotate allocentric BVC (n_r, n_ang) -> egocentric PW recall."""
        rotated_layers = bvc_activity[:, self._td_src]  # (n_r, n_h, n_ang)
        return np.tensordot(rotated_layers, hd_activity, axes=([1], [0])).astype(np.float32)

    def rotate_fov_mask_to_allo(self, fov_mask_ego: np.ndarray, hd_activity: np.ndarray) -> np.ndarray:
        """Project the 1D egocentric FOV mask (n_ang,) into allocentric compass angles."""
        rotated = fov_mask_ego[self._bu_src]  # (n_h, n_ang)
        return np.clip(hd_activity @ rotated, 0.0, 1.0).astype(np.float32)


class BoundaryVectorCells:
    """Allocentric Boundary Vector Cell (BVC) sheet with FOV-gated persistence.

    Each neuron (i, k) fires when an environmental boundary lies at distance r_i
    and allocentric compass direction phi_k from the agent.

    Key property:
      - Inside the currently visible allocentric FOV wedge, BVC activity blends
        toward the bottom-up RSC drive (so both newly observed walls AND cleared
        free-space rays update accurately).
      - Outside the current FOV, BVC neurons hold their stored activity (short-
        term allocentric boundary persistence across head turns!).
    """

    def __init__(self, spec: PolarGridSpec | None = None, write_alpha: float = 0.65):
        self.spec = spec or PolarGridSpec()
        self.write_alpha = float(write_alpha)
        self.activity = np.zeros((self.spec.n_r, self.spec.n_ang), dtype=np.float32)
        # Confidence / observation coverage per allocentric compass angle in [0, 1]
        self.angle_observed = np.zeros(self.spec.n_ang, dtype=np.float32)

    def reset(self) -> None:
        self.activity.fill(0.0)
        self.angle_observed.fill(0.0)

    def integrate_bottom_up(
        self,
        bvc_drive: np.ndarray,
        allo_fov_mask: np.ndarray,
    ) -> np.ndarray:
        """Update BVC sheet inside the currently visible allocentric FOV wedge.

        Crucial occlusion-aware detail:
          Within each visible compass ray phi_k, stereo vision can see up to
          the FIRST boundary along that ray (clearing free space in front of
          it), but cannot see BEHIND a closer occluding wall! So along rays
          where a boundary is detected at radius r_hit, we update cells up to
          r_hit + 1.5*sigma_r and preserve any previously remembered boundaries
          farther behind it.
        """
        mask_1d = allo_fov_mask.astype(np.float32)  # (n_ang,)
        vis_cols = mask_1d > 0.25

        # First-time seen angles accept evidence faster; re-visited angles EMA-smooth
        alpha_col = np.where(self.angle_observed < 0.5, 0.90, self.write_alpha) * mask_1d

        for k in np.nonzero(vis_cols)[0]:
            col_drive = bvc_drive[:, k]
            peak = float(col_drive.max())
            if peak > 0.35:
                # Find the nearest boundary peak along this ray so we don't erase
                # memorized boundaries occluded behind it!
                hit_idx = int(np.nonzero(col_drive > 0.35)[0][0])
                max_clear = min(self.spec.n_r, hit_idx + 3)
                a = float(alpha_col[k])
                self.activity[:max_clear, k] = (
                    (1.0 - a) * self.activity[:max_clear, k] + a * col_drive[:max_clear]
                )
                # Beyond the occluding wall, allow positive reinforcement only
                if max_clear < self.spec.n_r:
                    self.activity[max_clear:, k] = np.maximum(
                        self.activity[max_clear:, k], a * col_drive[max_clear:]
                    )
            else:
                # Clear ray (no boundary detected in FOV): gently clear free space
                a = float(alpha_col[k]) * 0.75
                self.activity[:, k] = (1.0 - a) * self.activity[:, k]

        self.angle_observed = np.clip(self.angle_observed + mask_1d * 0.85, 0.0, 1.0)
        return self.activity.copy()


class BBBEgoAlloStep1:
    """Step 1 Integrated Circuit: PW <-> RSC(HD) <-> BVCs.

    Provides:
      - `observe(pts_ego_xy, hd_rad)`: Bottom-up encoding PW -> RSC -> BVCs.
      - `recall_egocentric(query_hd_rad)`: Top-down projection BVCs -> RSC -> PW
        at any current OR hypothetical heading `query_hd_rad` (with bottom-up
        vision turned off!).
    """

    def __init__(self, spec: PolarGridSpec | None = None, write_alpha: float = 0.65):
        self.spec = spec or PolarGridSpec()
        self.pw = ParietalWindow(self.spec)
        self.hd = HeadDirectionPopulation(self.spec)
        self.rsc = RetrosplenialTransform(self.spec)
        self.bvc = BoundaryVectorCells(self.spec, write_alpha=write_alpha)

    def reset(self) -> None:
        self.bvc.reset()
        self.pw.activity.fill(0.0)

    def observe(self, pts_ego_xy: np.ndarray, hd_rad: float) -> dict[str, np.ndarray]:
        """Bottom-up step: encode egocentric stereo points into PW, rotate via RSC into BVCs."""
        pw_act = self.pw.encode_egocentric_points(pts_ego_xy)
        hd_act = self.hd.encode(hd_rad)
        bvc_drive = self.rsc.ego_to_allo(pw_act, hd_act)
        allo_fov = self.rsc.rotate_fov_mask_to_allo(self.pw.fov_mask, hd_act)
        bvc_act = self.bvc.integrate_bottom_up(bvc_drive, allo_fov)
        return {
            "pw": pw_act,
            "hd": hd_act,
            "bvc_drive": bvc_drive,
            "bvc": bvc_act,
            "allo_fov": allo_fov,
        }

    def recall_egocentric(self, query_hd_rad: float) -> np.ndarray:
        """Top-down step: project allocentric BVCs through RSC back into PW at `query_hd_rad`."""
        hd_act = self.hd.encode(query_hd_rad)
        pw_td = self.rsc.allo_to_ego(self.bvc.activity, hd_act)
        return self.pw.set_topdown(pw_td)

    def extract_ray_distances(self, activity_map: np.ndarray, thresh: float = 0.35) -> np.ndarray:
        """Decode nearest boundary distance (meters) per angular bin (NaN if no boundary)."""
        n_ang = self.spec.n_ang
        dists = np.full(n_ang, np.nan, dtype=np.float32)
        r_c = self.spec.r_centers
        for j in range(n_ang):
            col = activity_map[:, j]
            hits = np.nonzero(col >= thresh)[0]
            if hits.size == 0:
                continue
            # Local weighted mean around the first boundary peak
            first = int(hits[0])
            hi = min(self.spec.n_r, first + 3)
            lo = max(0, first - 1)
            w = col[lo:hi]
            dists[j] = float(np.sum(w * r_c[lo:hi]) / np.sum(w))
        return dists


# ---------------------------------------------------------------------------
# Step 2: Head Direction (HD) Ring Attractor + BVC Visual Anchoring
# ---------------------------------------------------------------------------

class HeadDirectionRingAttractor:
    """Continuous Head Direction (HD) Ring Attractor (Zhang 1996; BBB 2007).

    A circular population of `n_hd` neurons tuned to compass headings [-pi, pi)
    with three biologically grounded mechanisms:
      1. Local recurrent excitation (W_exc): sustains a coherent activity bump
         even in complete darkness.
      2. Global inhibitory interneuron (I): divisive/subtractive competition so
         only ONE single heading bump can win on the ring at a time.
      3. Asymmetric derivative shift weights (omega * W_shift): driven by head
         rotation velocity `omega_rad_s` (rad/s), smoothly sliding the bump
         around the ring via Taylor shift:
             f(theta - dtheta) ~= f(theta) - dtheta * f'(theta).
      4. Visual compass anchoring (`vis_input`): external input from matching
         egocentric PW against allocentric BVCs pulls the bump back onto true
         compass heading and cancels accumulated gyro bias/drift.
    """

    def __init__(
        self,
        n_hd: int = 72,
        sigma_bump_deg: float = 12.0,
        tau_s: float = 0.04,
    ):
        self.n_hd = int(n_hd)
        self.preferred_hd = np.linspace(-math.pi, math.pi, self.n_hd, endpoint=False, dtype=np.float32)
        self.d_theta = 2.0 * math.pi / self.n_hd
        self.sigma_rad = math.radians(sigma_bump_deg)
        self.tau_s = float(tau_s)

        # Pairwise circular angular difference delta[i, j] = wrap_pi(theta_i - theta_j)
        delta = wrap_pi(self.preferred_hd[:, None] - self.preferred_hd[None, :]).astype(np.float32)

        # 1) Symmetric local excitation kernel (Gaussian)
        w_exc = np.exp(-0.5 * (delta / self.sigma_rad) ** 2).astype(np.float32)
        w_exc /= (w_exc.sum(axis=1, keepdims=True) + 1e-8)
        self.W_exc = w_exc

        # 2) 4th-order local asymmetric ring-shift connectivity (Skaggs et al. 1995; Zhang 1996):
        #    Local +-1 and +-2 neighbor synapses implementing -dr/dtheta with <0.1% phase dispersion!
        W_shift = np.zeros((self.n_hd, self.n_hd), dtype=np.float32)
        for i in range(self.n_hd):
            W_shift[i, (i - 2) % self.n_hd] = -1.0 / (12.0 * self.d_theta)
            W_shift[i, (i - 1) % self.n_hd] = +8.0 / (12.0 * self.d_theta)
            W_shift[i, (i + 1) % self.n_hd] = -8.0 / (12.0 * self.d_theta)
            W_shift[i, (i + 2) % self.n_hd] = +1.0 / (12.0 * self.d_theta)
        self.W_shift = W_shift

        # State: firing rate bump r in [0, 1], normalized to unit sum for clean readout
        self.activity = np.zeros(self.n_hd, dtype=np.float32)
        self.inhibitory_I = 0.0
        self.reset(0.0)

    def reset(self, init_hd_rad: float = 0.0) -> np.ndarray:
        """Initialize the ring attractor with a clean bump at `init_hd_rad`."""
        d = wrap_pi(self.preferred_hd - float(init_hd_rad))
        bump = np.exp(-0.5 * (d / self.sigma_rad) ** 2).astype(np.float32)
        self.activity = bump / (float(bump.sum()) + 1e-8)
        self.inhibitory_I = float(self.activity.sum())
        return self.activity.copy()

    def step(
        self,
        omega_rad_s: float,
        dt_s: float = 1.0,
        vis_input: np.ndarray | None = None,
        vis_gain: float = 0.35,
        n_substeps: int = 20,
    ) -> np.ndarray:
        """Advance the HD ring attractor by `dt_s` under angular velocity `omega_rad_s`
        and optional visual compass anchoring `vis_input` (shape `(n_hd,)`).
        """
        r = self.activity.astype(np.float64)
        sub_dt = float(dt_s) / max(1, int(n_substeps))

        # Phase 1: Vestibular path integration via asymmetric derivative-coupled shift
        # Split large turns into small Euler/RK2 substeps so Taylor shift stays exact!
        W_exc = self.W_exc.astype(np.float64)
        W_shift = self.W_shift.astype(np.float64)
        for _ in range(n_substeps):
            def _deriv(state: np.ndarray) -> np.ndarray:
                # Symmetric local excitation stabilizes bump shape; asymmetric W_shift
                # slides it at exact head rotation velocity omega_rad_s
                exc = W_exc @ state
                stabilize = (exc - state) / 0.25
                shift = float(omega_rad_s) * (W_shift @ state)
                return stabilize + shift

            k1 = _deriv(r)
            r_mid = r + 0.5 * sub_dt * k1
            k2 = _deriv(r_mid)
            r = np.maximum(0.0, r + sub_dt * k2)
            # Global inhibitory interneuron I enforces conservation of total ring activity
            s = float(r.sum())
            if s > 1e-12:
                r /= s

        # Recurrent attractor sharpening (inhibitory interneuron I keeps bump width
        # constant over arbitrarily long dark trajectories without diffusing flat)
        if n_substeps > 0:
            I_glob = float(np.mean(r))
            r = np.maximum(0.0, r - 0.25 * I_glob) ** 1.12
            s = float(r.sum())
            if s > 1e-12:
                r /= s

        # Phase 2: Visual landmark / boundary anchoring (if strong visual cue is present)
        if vis_input is not None and vis_gain > 0.0:
            v = np.maximum(0.0, np.asarray(vis_input, dtype=np.float64))
            v_max = float(v.max())
            if v_max > 1e-6:
                v_norm = v / (float(v.sum()) + 1e-12)
                # Winner-take-all relaxation on the ring with external visual drive
                for _ in range(6):
                    # Combine recurrent ring support + external visual compass drive
                    drive = (1.0 - vis_gain) * (W_exc @ r) + vis_gain * v_norm
                    # Sharp nonlinear competition via inhibitory interneuron I
                    I_glob = float(np.mean(drive))
                    r = np.maximum(0.0, drive - 0.35 * I_glob) ** 1.35
                    s = float(r.sum())
                    if s > 1e-12:
                        r /= s

        self.activity = r.astype(np.float32)
        self.inhibitory_I = float(self.activity.sum())
        return self.activity.copy()

    def decode_angle(self) -> float:
        """Circular population-vector readout of the internal compass (radians)."""
        sin_m = float(np.sum(self.activity * np.sin(self.preferred_hd)))
        cos_m = float(np.sum(self.activity * np.cos(self.preferred_hd)))
        return math.atan2(sin_m, cos_m)

    def project_to_rsc(self, spec: PolarGridSpec, sigma_rsc_deg: float = 4.5) -> np.ndarray:
        """Project the `n_hd`-neuron ring attractor onto RSC's `n_ang` heading sub-layers."""
        hd_est = self.decode_angle()
        d = wrap_pi(spec.ang_centers - hd_est)
        sig = math.radians(sigma_rsc_deg)
        w = np.exp(-0.5 * (d / sig) ** 2).astype(np.float32)
        s = float(w.sum())
        return w / s if s > 1e-8 else w


class BBBEgoAlloStep2:
    """Step 2 Integrated Circuit: HD Ring Attractor + PW <-> RSC <-> BVCs.

    Eliminates oracle `hd_rad` after initialization! Instead:
      1. Integrates noisy head-rotation velocity `omega_rad_s` inside the
         Head Direction Ring Attractor (`hd_ring`).
      2. Computes a visual-compass anchoring signal `I_vis(psi)` by matching
         the current egocentric `PW` against the stored allocentric `BVCs`
         across candidate headings (weighted by prior coverage in BVCs).
      3. Injects `I_vis` into the HD Ring Attractor to cancel gyro drift, then
         projects the stabilized HD bump into `RSC` for bottom-up BVC updates
         and top-down `PW` recall.
    """

    def __init__(
        self,
        spec: PolarGridSpec | None = None,
        n_hd: int = 72,
        write_alpha: float = 0.65,
        use_visual_anchor: bool = True,
        vis_anchor_gain: float = 0.55,
    ):
        self.spec = spec or PolarGridSpec()
        self.pw = ParietalWindow(self.spec)
        self.rsc = RetrosplenialTransform(self.spec)
        self.bvc = BoundaryVectorCells(self.spec, write_alpha=write_alpha)
        self.hd_ring = HeadDirectionRingAttractor(n_hd=n_hd, sigma_bump_deg=11.0)
        self.use_visual_anchor = bool(use_visual_anchor)
        self.vis_anchor_gain = float(vis_anchor_gain)
        self.last_vis_compass = np.zeros(n_hd, dtype=np.float32)
        self.steps_since_anchor = 0
        self.gyro_bias_est = 0.0  # Online VOR / cerebellar gyro-bias estimate (rad/s)

    def reset(self, init_hd_rad: float = 0.0) -> None:
        self.bvc.reset()
        self.pw.activity.fill(0.0)
        self.hd_ring.reset(init_hd_rad)
        self.last_vis_compass.fill(0.0)
        self.steps_since_anchor = 0
        self.gyro_bias_est = 0.0

    def _compute_visual_compass(self, pw_act: np.ndarray) -> tuple[np.ndarray, float]:
        """Match current egocentric PW against stored allocentric BVCs within an
        uncertainty-gated cone around the HD ring attractor's current heading.

        Prevents false 'aliased' hijacks in unexplored territory: when looking
        at unmapped walls on Lap 1, distant walls 120 deg away cannot hijack
        the compass; as steps without an anchor accumulate, the search cone
        widens smoothly so loop closure at 360 deg snaps drift back to ~0 deg.
        """
        n_ang = self.spec.n_ang
        n_hd = self.hd_ring.n_hd
        fov_cols = np.nonzero(self.pw.fov_mask > 0.5)[0]
        pw_fov = pw_act[:, fov_cols]  # (n_r, n_fov)
        pw_energy = float(np.sum(pw_fov * pw_fov))
        if pw_energy < 1.2 or float(self.bvc.angle_observed.sum()) < 4.0:
            return np.zeros(n_hd, dtype=np.float32), 0.0

        pred_hd = self.hd_ring.decode_angle()
        # Uncertainty cone grows with steps since last visual anchor (18 deg -> 58 deg max)
        sigma_search_deg = min(58.0, 18.0 + 4.5 * self.steps_since_anchor)
        max_window_rad = math.radians(min(72.0, sigma_search_deg * 1.45))
        sigma_search_rad = math.radians(sigma_search_deg)

        scores = np.full(n_ang, -1.0, dtype=np.float32)
        bvc_act = self.bvc.activity
        obs = self.bvc.angle_observed

        for h in range(n_ang):
            d_h = abs(float(wrap_pi(float(self.spec.ang_centers[h]) - pred_hd)))
            if d_h > max_window_rad:
                continue
            src_cols = self.rsc._td_src[h, fov_cols]
            obs_w = (obs[src_cols] > 0.45).astype(np.float32)
            # Allow 30% FOV overlap on consecutive frames during exploration
            cov_frac = float(obs_w.sum()) / float(len(fov_cols))
            if cov_frac < 0.30:
                continue
            p_sub = pw_fov * obs_w[None, :]
            b_sub = bvc_act[:, src_cols] * obs_w[None, :]
            p_norm = float(np.linalg.norm(p_sub))
            b_norm = float(np.linalg.norm(b_sub))
            if p_norm < 0.85 or b_norm < 0.85:
                continue
            cos_sim = float(np.sum(p_sub * b_sub)) / (p_norm * b_norm + 1e-8)
            prior = math.exp(-0.5 * (d_h / sigma_search_rad) ** 2)
            scores[h] = cos_sim * (0.45 + 0.55 * cov_frac) * (0.35 + 0.65 * prior)

        best_score = float(scores.max())
        if best_score < 0.48:
            return np.zeros(n_hd, dtype=np.float32), 0.0

        valid = scores > 0.0
        logits = np.full(n_ang, -1e9, dtype=np.float64)
        logits[valid] = (scores[valid] - best_score) * 22.0
        probs_36 = np.exp(logits)
        probs_36 /= float(probs_36.sum()) + 1e-12

        # Upsample 36 -> n_hd via circular Gaussian kernel interpolation
        d_mat = wrap_pi(self.hd_ring.preferred_hd[:, None] - self.spec.ang_centers[None, :])
        k_sig = math.radians(max(3.0, 0.65 * (360.0 / self.spec.n_ang)))
        K = np.exp(-0.5 * (d_mat / k_sig) ** 2).astype(np.float32)
        vis_hd = K @ probs_36.astype(np.float32)
        vis_hd /= float(vis_hd.sum()) + 1e-8

        conf = float(np.clip((best_score - 0.48) / 0.35, 0.0, 1.0))
        return vis_hd.astype(np.float32), conf

    def observe(
        self,
        pts_ego_xy: np.ndarray,
        omega_rad_s: float,
        dt_s: float = 1.0,
        update_map: bool = True,
    ) -> dict[str, np.ndarray | float]:
        """Full Step 2 loop:
        1. Drive PW bottom-up from egocentric stereo points.
        2. Path-integrate bias-corrected `omega_rad_s` inside HD Ring Attractor.
        3. Anchor HD Ring Attractor with visual compass `PW x BVCs` (if enabled)
           and adapt online gyro bias estimate (cerebellar VOR calibration).
        4. Rotate PW -> BVCs via RSC using the HD Ring Attractor's internal compass!
        """
        pw_act = self.pw.encode_egocentric_points(pts_ego_xy)

        # First advance HD ring purely by vestibular head-rotation velocity (minus learned bias)
        omega_corr = float(omega_rad_s) - (self.gyro_bias_est if self.use_visual_anchor else 0.0)
        self.hd_ring.step(omega_rad_s=omega_corr, dt_s=dt_s, vis_input=None, vis_gain=0.0)
        hd_before = self.hd_ring.decode_angle()

        # Then compute visual-compass match against existing allocentric BVCs and anchor!
        vis_conf = 0.0
        if self.use_visual_anchor:
            vis_hd, vis_conf = self._compute_visual_compass(pw_act)
            self.last_vis_compass = vis_hd
            if vis_conf > 0.08:
                self.hd_ring.step(
                    omega_rad_s=0.0,
                    dt_s=0.0,
                    vis_input=vis_hd,
                    vis_gain=self.vis_anchor_gain * vis_conf,
                    n_substeps=0,
                )
                hd_after = self.hd_ring.decode_angle()
                # Cerebellar VOR gyro-bias adaptation from visual-vestibular prediction error
                if abs(omega_rad_s) > 1e-3 and dt_s > 0.0:
                    err_rate = float(wrap_pi(hd_before - hd_after)) / max(1e-3, float(dt_s) * (1 + self.steps_since_anchor))
                    self.gyro_bias_est = float(np.clip(self.gyro_bias_est + 0.35 * vis_conf * err_rate, -0.25, 0.25))
                self.steps_since_anchor = 0
            else:
                self.steps_since_anchor += 1
        else:
            self.last_vis_compass.fill(0.0)
            self.steps_since_anchor += 1

        hd_rsc = self.hd_ring.project_to_rsc(self.spec)
        if update_map:
            bvc_drive = self.rsc.ego_to_allo(pw_act, hd_rsc)
            allo_fov = self.rsc.rotate_fov_mask_to_allo(self.pw.fov_mask, hd_rsc)
            bvc_act = self.bvc.integrate_bottom_up(bvc_drive, allo_fov)
        else:
            bvc_act = self.bvc.activity.copy()

        return {
            "pw": pw_act,
            "hd_ring": self.hd_ring.activity.copy(),
            "hd_est_rad": self.hd_ring.decode_angle(),
            "vis_compass": self.last_vis_compass.copy(),
            "vis_conf": vis_conf,
            "bvc": bvc_act,
        }

    def recall_egocentric(self, query_hd_rad: float) -> np.ndarray:
        """Top-down recall BVCs -> RSC -> PW at any queried heading `query_hd_rad`."""
        d = wrap_pi(self.spec.ang_centers - float(query_hd_rad))
        hd_q = np.exp(-0.5 * (d / math.radians(4.5)) ** 2).astype(np.float32)
        hd_q /= float(hd_q.sum()) + 1e-8
        pw_td = self.rsc.allo_to_ego(self.bvc.activity, hd_q)
        return self.pw.set_topdown(pw_td)

    def extract_ray_distances(self, activity_map: np.ndarray, thresh: float = 0.35) -> np.ndarray:
        """Decode nearest boundary distance (meters) per angular bin (NaN if no boundary)."""
        n_ang = self.spec.n_ang
        dists = np.full(n_ang, np.nan, dtype=np.float32)
        r_c = self.spec.r_centers
        for j in range(n_ang):
            col = activity_map[:, j]
            hits = np.nonzero(col >= thresh)[0]
            if hits.size == 0:
                continue
            first = int(hits[0])
            hi = min(self.spec.n_r, first + 3)
            lo = max(0, first - 1)
            w = col[lo:hi]
            dists[j] = float(np.sum(w * r_c[lo:hi]) / np.sum(w))
        return dists


# ---------------------------------------------------------------------------
# Step 3a: Perirhinal Cortex (PR - Object Identity) <-> BVCs Spatial Binding
# ---------------------------------------------------------------------------

class PerirhinalObjectIdentity:
    """Perirhinal Cortex (PR): Object Identity population coupled to BVCs.

    Relationship to our Kahneman Object Files (`WorldState v2`):
      - Kahneman Object Files track *individual spatial instances* over time
        (velocity, occlusion permanence, metric bounding boxes).
      - Perirhinal Cortex (`PR`) in BBB (2007) represents *semantic object
        identities* (e.g. box, cylinder, sphere, capsule) as a neural population
        `A_PR[c] in [0, 1]` bidirectionally coupled to allocentric `BVCs`:
          * Bottom-up (`PW_obj -> RSC(HD) -> BVCs_obj -> PR`): seeing object c
            at an egocentric location updates its allocentric spatial channel
            `bvc_obj[c]` AND activates identity neuron `PR[c]`.
          * Top-down (`PR -> BVCs_obj -> RSC(HD) -> PW_obj`): activating a
            target identity `c` in `PR` ("where is the cylinder?") gates its
            allocentric spatial map `bvc_obj[c]` and projects it through `RSC`
            (using the live `HD` ring attractor) back into egocentric `PW`!
          * Visual-compass disambiguation: matching BOTH boundary `BVCs` AND
            identity-bound `BVCs_obj` against `PW` breaks 180-degree geometric
            room symmetries where walls alone look identical!
    """

    def __init__(
        self,
        object_names: tuple[str, ...] = ("box", "cylinder", "sphere", "capsule"),
        spec: PolarGridSpec | None = None,
        write_alpha: float = 0.70,
    ):
        self.object_names = tuple(object_names)
        self.n_obj = len(self.object_names)
        self.name_to_idx = {name: i for i, name in enumerate(self.object_names)}
        self.spec = spec or PolarGridSpec()
        self.write_alpha = float(write_alpha)

        # PR identity firing rates: 1.0 if object identity c is known/present in scene
        self.pr_activity = np.zeros(self.n_obj, dtype=np.float32)
        # Per-identity egocentric PW sheets and allocentric BVC sheets: (n_obj, n_r, n_ang)
        self.pw_obj = np.zeros((self.n_obj, self.spec.n_r, self.spec.n_ang), dtype=np.float32)
        self.bvc_obj = np.zeros((self.n_obj, self.spec.n_r, self.spec.n_ang), dtype=np.float32)
        # Track whether each identity has been confidently localized in allocentric space
        self.obj_localized = np.zeros(self.n_obj, dtype=np.float32)

    def reset(self) -> None:
        self.pr_activity.fill(0.0)
        self.pw_obj.fill(0.0)
        self.bvc_obj.fill(0.0)
        self.obj_localized.fill(0.0)

    def encode_egocentric_objects(
        self,
        obj_pts_ego: dict[str, np.ndarray],
        pw_template: ParietalWindow,
    ) -> np.ndarray:
        """Encode per-object egocentric 2D stereo points into `pw_obj` (n_obj, n_r, n_ang).

        Applies a geometry-only front-surface-to-center radius correction:
        stereo only sees the front face of a 3D object, so estimating the object's
        half-width from its horizontal spread shifts the radial cloud from the
        front surface to the approximate geometric center (zero GT!).
        """
        self.pw_obj.fill(0.0)
        for name, pts in obj_pts_ego.items():
            idx = self.name_to_idx.get(name)
            if idx is None or pts is None or len(pts) == 0:
                continue
            pts_c = np.asarray(pts, dtype=np.float32)
            # Estimate object half-width from 10th-90th percentile spread in egocentric x
            if len(pts_c) >= 12:
                w_est = float(np.percentile(pts_c[:, 0], 90) - np.percentile(pts_c[:, 0], 10))
                r_offset = float(np.clip(0.45 * w_est, 0.0, 0.075))
                if r_offset > 0.005:
                    norms = np.hypot(pts_c[:, 0], pts_c[:, 1])
                    scale = (norms + r_offset) / np.maximum(norms, 1e-4)
                    pts_c = pts_c * scale[:, None]
            # Use lower synaptic threshold for compact objects (fewer pixels than wide walls)
            self.pw_obj[idx] = pw_template.encode_egocentric_points(
                pts_c, synaptic_thresh=4.5, sat_scale=11.0
            )
        return self.pw_obj.copy()

    def integrate_bottom_up(
        self,
        rsc: RetrosplenialTransform,
        hd_rsc: np.ndarray,
        allo_fov_mask: np.ndarray,
    ) -> None:
        """Rotate per-object `pw_obj` through RSC into allocentric `bvc_obj` and update `PR`."""
        vis_cols = allo_fov_mask > 0.30
        for idx in range(self.n_obj):
            pw_c = self.pw_obj[idx]
            peak_in_view = float(pw_c.max())
            drive = rsc.ego_to_allo(pw_c, hd_rsc)
            if peak_in_view >= 0.35:
                # Object c is currently visible -> write cleanly into allocentric BVC channel c
                if self.obj_localized[idx] < 0.5:
                    self.bvc_obj[idx] = drive
                else:
                    a = self.write_alpha
                    self.bvc_obj[idx] = (1.0 - a) * self.bvc_obj[idx] + a * drive
                self.pr_activity[idx] = min(1.0, max(self.pr_activity[idx], peak_in_view))
                self.obj_localized[idx] = 1.0
            elif self.obj_localized[idx] > 0.5:
                # If object c was NOT seen in the currently visible FOV wedge, decay false ghosts
                # ONLY inside the visible FOV (preserve memory outside FOV!)
                a_clear = 0.25 * allo_fov_mask[None, :]
                self.bvc_obj[idx] = (1.0 - a_clear) * self.bvc_obj[idx]

    def decode_polar_peak(self, map_2d: np.ndarray, thresh: float = 0.28) -> tuple[float, float] | None:
        """Decode (r_m, angle_rad) peak of a single-object polar activity map."""
        peak = float(map_2d.max())
        if peak < thresh:
            return None
        # Weighted circular-radial centroid around pixels >= 0.5 * peak
        mask = map_2d >= max(thresh, 0.55 * peak)
        w = map_2d[mask]
        ys, xs = np.nonzero(mask)
        r_vals = self.spec.r_centers[ys]
        a_vals = self.spec.ang_centers[xs]
        r_est = float(np.sum(w * r_vals) / np.sum(w))
        sin_m = float(np.sum(w * np.sin(a_vals)))
        cos_m = float(np.sum(w * np.cos(a_vals)))
        return r_est, math.atan2(sin_m, cos_m)


class BBBEgoAlloStep3a(BBBEgoAlloStep2):
    """Step 3a Integrated Circuit: Step 2 (HD + PW <-> RSC <-> BVCs) + PR Object Identity.

    Extends Step 2 in two exact ways from the BBB (2007) diagram:
      1. Bidirectional `BVCs <-> PR` spatial-identity binding:
         - Bottom-up: stores each object's allocentric polar map in `pr.bvc_obj[c]`.
         - Top-down: `recall_object_egocentric(name)` cues `PR[c]` -> gates
           `bvc_obj[c]` -> rotates via `RSC(HD)` -> lights up the object's
           egocentric `(distance, bearing)` in `PW` even when behind the robot!
      2. Semantic-assisted visual compass anchoring:
         - Combines boundary `BVCs` match + object-identity `PR/BVCs_obj` match
           when anchoring the `HD` ring attractor, breaking 180-degree geometric
           wall symmetries!
    """

    def __init__(
        self,
        spec: PolarGridSpec | None = None,
        object_names: tuple[str, ...] = ("box", "cylinder", "sphere", "capsule"),
        n_hd: int = 72,
        write_alpha: float = 0.65,
        use_visual_anchor: bool = True,
        vis_anchor_gain: float = 0.65,
        use_pr_for_hd_anchor: bool = True,
    ):
        super().__init__(
            spec=spec,
            n_hd=n_hd,
            write_alpha=write_alpha,
            use_visual_anchor=use_visual_anchor,
            vis_anchor_gain=vis_anchor_gain,
        )
        self.pr = PerirhinalObjectIdentity(object_names=object_names, spec=self.spec)
        self.use_pr_for_hd_anchor = bool(use_pr_for_hd_anchor)
        self._pw_obj_encoder = ParietalWindow(self.spec)

    def reset(self, init_hd_rad: float = 0.0) -> None:
        super().reset(init_hd_rad)
        self.pr.reset()

    def _compute_visual_compass_with_pr(
        self,
        pw_wall: np.ndarray,
        pw_obj: np.ndarray,
        global_relocalize: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Compute visual compass combining boundary BVCs + PR object-identity BVCs.

        When `global_relocalize=True` (e.g., kidnapped/disoriented robot), searches
        all 360 degrees with zero prior so we can directly test whether `BVCs + PR`
        breaks geometric room symmetry where `BVCs` alone fails!
        """
        n_ang = self.spec.n_ang
        n_hd = self.hd_ring.n_hd
        fov_cols = np.nonzero(self.pw.fov_mask > 0.5)[0]
        pw_w_fov = pw_wall[:, fov_cols]
        pw_o_fov = pw_obj[:, :, fov_cols]  # (n_obj, n_r, n_fov)

        has_wall_view = float(np.sum(pw_w_fov * pw_w_fov)) >= 1.2
        has_obj_view = self.use_pr_for_hd_anchor and (float(np.sum(pw_o_fov * pw_o_fov)) >= 0.4)
        if (not has_wall_view and not has_obj_view) or float(self.bvc.angle_observed.sum()) < 4.0:
            return np.zeros(n_hd, dtype=np.float32), 0.0

        pred_hd = self.hd_ring.decode_angle()
        sigma_search_deg = min(58.0, 18.0 + 4.5 * self.steps_since_anchor)
        max_window_rad = math.pi + 0.1 if global_relocalize else math.radians(min(72.0, sigma_search_deg * 1.45))
        sigma_search_rad = math.radians(sigma_search_deg)

        scores = np.full(n_ang, -1.0, dtype=np.float32)
        bvc_act = self.bvc.activity
        obs = self.bvc.angle_observed

        for h in range(n_ang):
            d_h = abs(float(wrap_pi(float(self.spec.ang_centers[h]) - pred_hd)))
            if d_h > max_window_rad:
                continue
            src_cols = self.rsc._td_src[h, fov_cols]
            obs_w = (obs[src_cols] > 0.45).astype(np.float32)
            cov_frac = float(obs_w.sum()) / float(len(fov_cols))
            if cov_frac < 0.30:
                continue

            # 1) Boundary BVC visual match
            wall_score = 0.0
            if has_wall_view:
                p_sub = pw_w_fov * obs_w[None, :]
                b_sub = bvc_act[:, src_cols] * obs_w[None, :]
                pn, bn = float(np.linalg.norm(p_sub)), float(np.linalg.norm(b_sub))
                if pn >= 0.85 and bn >= 0.85:
                    wall_score = float(np.sum(p_sub * b_sub)) / (pn * bn + 1e-8)

            # 2) PR Object-Identity BVC match (breaks geometric wall symmetry!)
            obj_score = 0.0
            obj_weight = 0.0
            if has_obj_view:
                p_o = pw_o_fov * obs_w[None, None, :]
                b_o = self.pr.bvc_obj[:, :, src_cols] * obs_w[None, None, :]
                pon, bon = float(np.linalg.norm(p_o)), float(np.linalg.norm(b_o))
                if pon >= 0.45:
                    if bon >= 0.45:
                        obj_score = float(np.sum(p_o * b_o)) / (pon * bon + 1e-8)
                    else:
                        # Seeing a known object where the map says NO object -> strong mismatch!
                        obj_score = -0.35
                    obj_weight = 0.55

            if wall_score <= 0.0 and obj_weight == 0.0:
                continue

            combined = (1.0 - obj_weight) * wall_score + obj_weight * obj_score
            if global_relocalize:
                scores[h] = combined * (0.45 + 0.55 * cov_frac)
            else:
                prior = math.exp(-0.5 * (d_h / sigma_search_rad) ** 2)
                scores[h] = combined * (0.45 + 0.55 * cov_frac) * (0.35 + 0.65 * prior)

        best_score = float(scores.max())
        if best_score < 0.38:
            return np.zeros(n_hd, dtype=np.float32), 0.0

        valid = scores > -0.5
        logits = np.full(n_ang, -1e9, dtype=np.float64)
        logits[valid] = (scores[valid] - best_score) * 24.0
        probs_36 = np.exp(logits)
        probs_36 /= float(probs_36.sum()) + 1e-12

        d_mat = wrap_pi(self.hd_ring.preferred_hd[:, None] - self.spec.ang_centers[None, :])
        k_sig = math.radians(max(3.0, 0.65 * (360.0 / self.spec.n_ang)))
        K = np.exp(-0.5 * (d_mat / k_sig) ** 2).astype(np.float32)
        vis_hd = K @ probs_36.astype(np.float32)
        vis_hd /= float(vis_hd.sum()) + 1e-8

        conf = float(np.clip((best_score - 0.38) / 0.42, 0.0, 1.0))
        return vis_hd.astype(np.float32), conf

    def observe_with_objects(
        self,
        wall_pts_ego: np.ndarray,
        obj_pts_ego: dict[str, np.ndarray],
        omega_rad_s: float,
        dt_s: float = 1.0,
        update_map: bool = True,
        global_relocalize: bool = False,
    ) -> dict[str, np.ndarray | float]:
        """Step 3a observation loop: PW(walls + objects) <-> RSC(HD) <-> BVCs + PR."""
        pw_wall = self.pw.encode_egocentric_points(wall_pts_ego)
        pw_obj = self.pr.encode_egocentric_objects(obj_pts_ego, self._pw_obj_encoder)

        # Advance HD ring via bias-corrected head rotation velocity
        omega_corr = float(omega_rad_s) - (self.gyro_bias_est if self.use_visual_anchor else 0.0)
        if not global_relocalize:
            self.hd_ring.step(omega_rad_s=omega_corr, dt_s=dt_s, vis_input=None, vis_gain=0.0)
        hd_before = self.hd_ring.decode_angle()

        # Visual-compass anchoring using BOTH boundaries (BVCs) and object identities (PR)
        vis_conf = 0.0
        if self.use_visual_anchor:
            vis_hd, vis_conf = self._compute_visual_compass_with_pr(
                pw_wall, pw_obj, global_relocalize=global_relocalize
            )
            self.last_vis_compass = vis_hd
            if vis_conf > 0.08:
                gain = 1.0 if global_relocalize else (self.vis_anchor_gain * vis_conf)
                self.hd_ring.step(
                    omega_rad_s=0.0,
                    dt_s=0.0,
                    vis_input=vis_hd,
                    vis_gain=gain,
                    n_substeps=0,
                )
                hd_after = self.hd_ring.decode_angle()
                if (not global_relocalize) and abs(omega_rad_s) > 1e-3 and dt_s > 0.0:
                    err_rate = float(wrap_pi(hd_before - hd_after)) / max(1e-3, float(dt_s) * (1 + self.steps_since_anchor))
                    self.gyro_bias_est = float(np.clip(self.gyro_bias_est + 0.35 * vis_conf * err_rate, -0.25, 0.25))
                self.steps_since_anchor = 0
            else:
                self.steps_since_anchor += 1
        else:
            self.last_vis_compass.fill(0.0)
            self.steps_since_anchor += 1

        hd_rsc = self.hd_ring.project_to_rsc(self.spec)
        if update_map:
            bvc_drive = self.rsc.ego_to_allo(pw_wall, hd_rsc)
            allo_fov = self.rsc.rotate_fov_mask_to_allo(self.pw.fov_mask, hd_rsc)
            bvc_act = self.bvc.integrate_bottom_up(bvc_drive, allo_fov)
            self.pr.integrate_bottom_up(self.rsc, hd_rsc, allo_fov)
        else:
            bvc_act = self.bvc.activity.copy()

        return {
            "pw": pw_wall,
            "pw_obj": pw_obj,
            "hd_ring": self.hd_ring.activity.copy(),
            "hd_est_rad": self.hd_ring.decode_angle(),
            "vis_compass": self.last_vis_compass.copy(),
            "vis_conf": vis_conf,
            "bvc": bvc_act,
            "pr": self.pr.pr_activity.copy(),
        }

    def recall_object_egocentric(
        self,
        object_name: str,
        query_hd_rad: float | None = None,
    ) -> dict[str, object]:
        """Top-down identity-cued recall: PR[c] -> BVCs_obj[c] -> RSC(HD) -> PW!

        If `query_hd_rad` is None, uses the live internal `HD` Ring Attractor heading.
        Returns the projected egocentric polar map AND decoded `(r_m, bearing_rad)`.
        """
        idx = self.pr.name_to_idx[object_name]
        if query_hd_rad is None:
            hd_rsc = self.hd_ring.project_to_rsc(self.spec)
        else:
            d = wrap_pi(self.spec.ang_centers - float(query_hd_rad))
            hd_rsc = np.exp(-0.5 * (d / math.radians(4.5)) ** 2).astype(np.float32)
            hd_rsc /= float(hd_rsc.sum()) + 1e-8

        # Gate allocentric spatial channel by PR identity neuron activity
        allo_gated = self.pr.pr_activity[idx] * self.pr.bvc_obj[idx]
        pw_obj_td = self.rsc.allo_to_ego(allo_gated, hd_rsc)
        peak = self.pr.decode_polar_peak(pw_obj_td, thresh=0.22)
        return {
            "object_name": object_name,
            "pr_firing": float(self.pr.pr_activity[idx]),
            "pw_obj_map": pw_obj_td,
            "ego_polar": peak,  # (r_m, bearing_rad) or None
        }


# ---------------------------------------------------------------------------
# Step 3b: Hippocampal CA3 Place-Cell Recurrent Attractor ("Remembering the Past")
# ---------------------------------------------------------------------------

class CA3PlaceCellAttractor:
    """Hippocampal CA3 Recurrent Autoassociative Memory (Byrne, Becker & Burgess 2007).

    Implements the Medial Temporal pattern-completion loop:
      - Bidirectional Hebbian synapses binding:
          * `BVCs` (allocentric wall geometry) <-> `CA3` Place Cells
          * `PR` (object identities + object-bound spatial channels) <-> `CA3`
      - Recurrent autoassociative synapses (`W_rec`) + global winner-take-all
        inhibition inside `CA3`:
          c_{t+1} = normalize( ReLU( (1 - beta) * h_cue + beta * (W_rec @ c_t) - inh )^p )

    Given ONLY a partial sensory cue (e.g. one 56-deg stereo glance showing 1 object
    and 15% of the room's walls), CA3:
      1. Projects the visible cue wedge into CA3 place cells (masked by the
         currently observed FOV so unseen 85% zeros do NOT penalize the match).
      2. Runs recurrent attractor dynamics until a single remembered place/room
         ensemble wins cleanly.
      3. Projects top-down (`CA3 -> BVCs` and `CA3 -> PR`) to reconstruct the
         ENTIRE 360-degree room (all unseen walls + all unseen objects!).
    """

    def __init__(
        self,
        spec: PolarGridSpec,
        n_obj: int = 4,
        max_places: int = 32,
        cells_per_place: int = 8,
    ):
        self.spec = spec
        self.n_obj = int(n_obj)
        self.max_places = int(max_places)
        self.cells_per_place = int(cells_per_place)
        self.n_ca3 = self.max_places * self.cells_per_place

        self.bvc_dim = self.spec.n_r * self.spec.n_ang
        self.obj_dim = self.n_obj * self.spec.n_r * self.spec.n_ang

        # Hebbian synaptic weight matrices:
        #   W_ca3_bvc: (n_ca3, bvc_dim) — stored wall BVC patterns per place cell
        #   W_ca3_obj: (n_ca3, obj_dim) — stored PR-bound object BVC patterns
        #   W_ca3_pr:  (n_ca3, n_obj)   — stored PR identity presence vector
        #   W_rec:     (n_ca3, n_ca3)   — recurrent autoassociative CA3 weights
        self.W_ca3_bvc = np.zeros((self.n_ca3, self.bvc_dim), dtype=np.float32)
        self.W_ca3_obj = np.zeros((self.n_ca3, self.obj_dim), dtype=np.float32)
        self.W_ca3_pr = np.zeros((self.n_ca3, self.n_obj), dtype=np.float32)
        self.W_rec = np.zeros((self.n_ca3, self.n_ca3), dtype=np.float32)

        self.n_stored = 0
        self.place_labels: list[str] = []
        self.activity = np.zeros(self.n_ca3, dtype=np.float32)

    def reset_state(self) -> None:
        """Clear transient CA3 firing activity (keeps learned Hebbian weights!)."""
        self.activity.fill(0.0)

    def clear_memories(self) -> None:
        """Erase all stored Hebbian weights."""
        self.W_ca3_bvc.fill(0.0)
        self.W_ca3_obj.fill(0.0)
        self.W_ca3_pr.fill(0.0)
        self.W_rec.fill(0.0)
        self.n_stored = 0
        self.place_labels.clear()
        self.activity.fill(0.0)

    def store_place(
        self,
        bvc_walls: np.ndarray,
        bvc_objs: np.ndarray,
        pr_activity: np.ndarray,
        label: str = "",
    ) -> int:
        """One-shot Hebbian encoding of a complete allocentric scene into a CA3 place ensemble."""
        if self.n_stored >= self.max_places:
            raise RuntimeError(f"CA3 capacity ({self.max_places} places) reached.")
        slot = self.n_stored
        self.n_stored += 1
        self.place_labels.append(label or f"place_{slot}")

        # Sparse orthogonal place-cell ensemble for this episode (normalized L1 = 1)
        c = np.zeros(self.n_ca3, dtype=np.float32)
        s0 = slot * self.cells_per_place
        s1 = s0 + self.cells_per_place
        c[s0:s1] = 1.0 / float(self.cells_per_place)

        # Hebbian outer-product updates:
        #   Delta W_rec = c * c^T (autoassociative attractor basin for this place!)
        #   Delta W_ca3_x = (cells_per_place * c) * x^T (so readout c^T @ W_ca3_x = x!)
        b_flat = bvc_walls.reshape(-1).astype(np.float32)
        o_flat = bvc_objs.reshape(-1).astype(np.float32)
        p_vec = pr_activity.reshape(-1).astype(np.float32)

        self.W_rec += np.outer(c * self.cells_per_place, c)
        self.W_ca3_bvc[s0:s1] = b_flat[None, :]
        self.W_ca3_obj[s0:s1] = o_flat[None, :]
        self.W_ca3_pr[s0:s1] = p_vec[None, :]

        self.activity = c.copy()
        return slot

    def recall_from_partial_cue(
        self,
        cue_bvc_walls: np.ndarray,
        cue_bvc_objs: np.ndarray,
        cue_allo_fov_mask: np.ndarray,
        n_iters: int = 10,
        wall_weight: float = 0.40,
        obj_weight: float = 0.60,
    ) -> dict[str, object]:
        """Pattern-complete a full 360-deg scene from a partial allocentric FOV cue!

        Only compares stored CA3 memories against the CURRENTLY VISIBLE allocentric
        FOV columns (`cue_allo_fov_mask > 0.35`), so unseen 85% zeros never dilute
        the bottom-up cue into CA3. Then runs recurrent CA3 attractor competition
        and projects top-down (`CA3 -> BVCs + PR`) to reconstruct the full room.
        """
        if self.n_stored == 0:
            return {
                "winner_slot": -1,
                "winner_label": "",
                "confidence": 0.0,
                "ca3_activity": self.activity.copy(),
                "reconstructed_bvc": np.zeros_like(cue_bvc_walls),
                "reconstructed_bvc_obj": np.zeros_like(cue_bvc_objs),
                "reconstructed_pr": np.zeros(self.n_obj, dtype=np.float32),
            }

        vis_cols = (cue_allo_fov_mask > 0.35).astype(np.float32)  # (n_ang,)
        vis_2d = np.broadcast_to(vis_cols[None, :], (self.spec.n_r, self.spec.n_ang)).reshape(-1)
        vis_3d = np.broadcast_to(vis_cols[None, None, :], (self.n_obj, self.spec.n_r, self.spec.n_ang)).reshape(-1)

        qb = cue_bvc_walls.reshape(-1).astype(np.float32) * vis_2d
        qo = cue_bvc_objs.reshape(-1).astype(np.float32) * vis_3d
        qb_norm = float(np.linalg.norm(qb))
        qo_norm = float(np.linalg.norm(qo))

        # 1) Bottom-up sensory drive into CA3 (only active cells up to n_stored * cells_per_place)
        n_act = self.n_stored * self.cells_per_place
        h_cue = np.zeros(self.n_ca3, dtype=np.float32)

        # Compute masked cosine match for each stored place cell
        wb_vis = self.W_ca3_bvc[:n_act] * vis_2d[None, :]
        wo_vis = self.W_ca3_obj[:n_act] * vis_3d[None, :]

        wall_sim = np.zeros(n_act, dtype=np.float32)
        if qb_norm >= 0.45:
            wb_norms = np.linalg.norm(wb_vis, axis=1)
            valid_w = wb_norms >= 0.45
            wall_sim[valid_w] = (wb_vis[valid_w] @ qb) / (wb_norms[valid_w] * qb_norm + 1e-8)

        obj_sim = np.zeros(n_act, dtype=np.float32)
        has_obj_cue = qo_norm >= 0.30
        if has_obj_cue:
            wo_norms = np.linalg.norm(wo_vis, axis=1)
            valid_o = wo_norms >= 0.30
            obj_sim[valid_o] = (wo_vis[valid_o] @ qo) / (wo_norms[valid_o] * qo_norm + 1e-8)
            # Strong mismatch penalty if the cue sees an object where a stored room has NONE
            obj_sim[~valid_o] = -0.25

        if has_obj_cue:
            h_cue[:n_act] = np.maximum(0.0, wall_weight * wall_sim + obj_weight * obj_sim)
        else:
            h_cue[:n_act] = np.maximum(0.0, wall_sim)

        # Normalize cue drive into initial CA3 state
        c = h_cue.copy()
        s = float(c.sum())
        if s > 1e-8:
            c /= s

        # 2) Recurrent CA3 Attractor Dynamics (autoassociation + global inhibition)
        #    Repeatedly amplifies the winning place ensemble and suppresses competitors!
        W_rec = self.W_rec[:n_act, :n_act]
        c_act = c[:n_act].astype(np.float64)
        h_act = h_cue[:n_act].astype(np.float64)
        for _ in range(n_iters):
            rec_drive = W_rec @ c_act
            combined = 0.25 * h_act + 0.75 * rec_drive
            # Global inhibitory threshold (competition among stored rooms)
            inh = 0.72 * float(np.mean(combined[combined > 0])) if np.any(combined > 0) else 0.0
            c_act = np.maximum(0.0, combined - inh) ** 1.85
            cs = float(c_act.sum())
            if cs > 1e-12:
                c_act /= cs

        c = np.zeros(self.n_ca3, dtype=np.float32)
        c[:n_act] = c_act.astype(np.float32)
        self.activity = c.copy()

        # Decode winning place slot and confidence
        slot_scores = np.array(
            [float(c[k * self.cells_per_place : (k + 1) * self.cells_per_place].sum()) for k in range(self.n_stored)],
            dtype=np.float32,
        )
        winner_slot = int(np.argmax(slot_scores))
        confidence = float(slot_scores[winner_slot])

        # 3) Top-Down Episodic Reconstruction: CA3 -> BVCs + PR!
        rec_bvc = (c @ self.W_ca3_bvc).reshape(self.spec.n_r, self.spec.n_ang).astype(np.float32)
        rec_obj = (c @ self.W_ca3_obj).reshape(self.n_obj, self.spec.n_r, self.spec.n_ang).astype(np.float32)
        rec_pr = (c @ self.W_ca3_pr).reshape(self.n_obj).astype(np.float32)

        return {
            "winner_slot": winner_slot,
            "winner_label": self.place_labels[winner_slot],
            "confidence": confidence,
            "slot_scores": slot_scores,
            "ca3_activity": c.copy(),
            "reconstructed_bvc": np.clip(rec_bvc, 0.0, 1.0),
            "reconstructed_bvc_obj": np.clip(rec_obj, 0.0, 1.0),
            "reconstructed_pr": np.clip(rec_pr, 0.0, 1.0),
        }


class BBBEgoAlloStep3b(BBBEgoAlloStep3a):
    """Step 3b Complete "Remembering the Past" Circuit:
      PW <-> RSC(HD) <-> [BVCs <-> PR <-> CA3 Place Cells]

    Adds long-term episodic storage (`store_current_place`) and partial-cue
    pattern completion (`remember_from_partial_glance`) on top of Step 3a:
      - Given ONE narrow stereo glance in a previously visited room (after
        wiping working memory), CA3 pattern-completes the entire 360-degree
        allocentric layout (unseen walls + unseen objects) and projects them
        top-down through RSC(HD) into egocentric PW!
    """

    def __init__(
        self,
        spec: PolarGridSpec | None = None,
        object_names: tuple[str, ...] = ("box", "cylinder", "sphere", "capsule"),
        n_hd: int = 72,
        max_places: int = 32,
        write_alpha: float = 0.65,
        use_visual_anchor: bool = True,
        vis_anchor_gain: float = 0.65,
        use_pr_for_hd_anchor: bool = True,
    ):
        super().__init__(
            spec=spec,
            object_names=object_names,
            n_hd=n_hd,
            write_alpha=write_alpha,
            use_visual_anchor=use_visual_anchor,
            vis_anchor_gain=vis_anchor_gain,
            use_pr_for_hd_anchor=use_pr_for_hd_anchor,
        )
        self.ca3 = CA3PlaceCellAttractor(spec=self.spec, n_obj=len(object_names), max_places=max_places)

    def reset_working_memory(self, init_hd_rad: float = 0.0) -> None:
        """Wipe transient working memory (PW, BVCs, PR) while KEEPING long-term CA3 weights!"""
        super().reset(init_hd_rad)
        self.ca3.reset_state()

    def store_current_place(self, label: str = "") -> int:
        """Commit the current allocentric BVCs + PR scene into long-term CA3 Hebbian memory."""
        return self.ca3.store_place(
            bvc_walls=self.bvc.activity,
            bvc_objs=self.pr.bvc_obj,
            pr_activity=self.pr.pr_activity,
            label=label,
        )

    def remember_from_partial_glance(
        self,
        wall_pts_ego: np.ndarray,
        obj_pts_ego: dict[str, np.ndarray],
        hd_rad: float,
        blend_memory: float = 0.85,
    ) -> dict[str, object]:
        """Full "Remembering the Past" loop from ONE single partial stereo glance:
          1. Encode partial glance bottom-up: PW -> RSC(HD) -> BVCs + PR (only ~15% FOV).
          2. Cue CA3 Place-Cell Recurrent Attractor -> pattern-complete full 360-deg scene.
          3. Write reconstructed unseen walls & objects top-down into BVCs + PR,
             preserving live sensory evidence inside the currently visible FOV!
          4. Project full remembered scene top-down into PW (`BVCs -> RSC(HD) -> PW`).
        """
        self.hd_ring.reset(hd_rad)
        hd_rsc = self.hd_ring.project_to_rsc(self.spec)

        # 1) Bottom-up encoding of the single partial glance
        pw_wall = self.pw.encode_egocentric_points(wall_pts_ego)
        pw_obj = self.pr.encode_egocentric_objects(obj_pts_ego, self._pw_obj_encoder)
        allo_fov = self.rsc.rotate_fov_mask_to_allo(self.pw.fov_mask, hd_rsc)

        cue_bvc = self.rsc.ego_to_allo(pw_wall, hd_rsc)
        cue_obj = np.stack([self.rsc.ego_to_allo(pw_obj[i], hd_rsc) for i in range(self.pr.n_obj)], axis=0)

        # 2) CA3 Recurrent Pattern Completion
        rec = self.ca3.recall_from_partial_cue(cue_bvc, cue_obj, allo_fov)

        # 3) Occlusion-aware top-down fill of unseen space into BVCs + PR:
        #    Inside the visible FOV cone, live stereo sees ONLY up to the FIRST
        #    wall along each ray. Behind that occluding wall, keep CA3 memory
        #    instead of overwriting hidden objects with zeros!
        vis_mask = np.broadcast_to(allo_fov[None, :], (self.spec.n_r, self.spec.n_ang)).copy()
        r_c = self.spec.r_centers
        for k in np.nonzero(allo_fov > 0.25)[0]:
            hits = np.nonzero(cue_bvc[:, k] > 0.35)[0]
            if hits.size > 0:
                first_wall_idx = int(hits[0])
                # Beyond the occluding wall (+2 radial bins margin), trust CA3 memory!
                cut = min(self.spec.n_r, first_wall_idx + 2)
                vis_mask[cut:, k] = 0.0

        self.bvc.activity = np.clip(
            vis_mask * cue_bvc + (1.0 - vis_mask) * (blend_memory * rec["reconstructed_bvc"]),
            0.0,
            1.0,
        ).astype(np.float32)
        self.bvc.angle_observed = np.ones(self.spec.n_ang, dtype=np.float32)

        vis_3d = vis_mask[None, :, :]
        self.pr.bvc_obj = np.clip(
            vis_3d * cue_obj + (1.0 - vis_3d) * (blend_memory * rec["reconstructed_bvc_obj"]),
            0.0,
            1.0,
        ).astype(np.float32)
        self.pr.pr_activity = np.maximum(
            (pw_obj.max(axis=(1, 2)) >= 0.30).astype(np.float32),
            rec["reconstructed_pr"],
        )
        self.pr.obj_localized = (self.pr.bvc_obj.max(axis=(1, 2)) >= 0.25).astype(np.float32)

        # 4) Top-down projection back into Parietal Window (PW) at current heading
        pw_recalled = self.rsc.allo_to_ego(self.bvc.activity, hd_rsc)
        self.pw.set_topdown(pw_recalled)

        return {
            "winner_slot": rec["winner_slot"],
            "winner_label": rec["winner_label"],
            "confidence": rec["confidence"],
            "slot_scores": rec["slot_scores"],
            "allo_fov": allo_fov,
            "cue_bvc": cue_bvc,
            "reconstructed_bvc": self.bvc.activity.copy(),
            "pw_recalled": pw_recalled,
        }


# ---------------------------------------------------------------------------
# Step 4: Translational Velocity Gating + Mental Navigation ("Imagining the Future")
# ---------------------------------------------------------------------------

class TranslationalVelocityGate:
    """Translational Velocity Gating on the PW <-> RSC <-> BVCs pathway (BBB 2007).

    In Byrne, Becker & Burgess (2007), moving the body by a planned displacement
    `(dx_w, dy_w)` in allocentric world coordinates shifts every environmental
    boundary and object in the opposite direction relative to the agent:
        (x', y') = (x - dx_w, y - dy_w)

    Because BVCs live in agent-centered allocentric polar coordinates `(r, phi)`,
    for every target BVC neuron `(r'_i, phi'_k)` at the future pose, its source
    location in the current BVC sheet is:
        x_src = r'_i * sin(phi'_k) + dx_w
        y_src = r'_i * cos(phi'_k) + dy_w
        r_src = hypot(x_src, y_src),   phi_src = atan2(x_src, y_src)

    Bilinear interpolation in `(r_src, phi_src)` (with circular angle wrap)
    cleanly warps any allocentric polar sheet (walls or PR object channels) to
    the imagined future body position in ~0.3 ms without overwriting live memory!
    """

    def __init__(self, spec: PolarGridSpec):
        self.spec = spec
        self.r_min = float(spec.r_min_m)
        self.r_max = float(spec.r_max_m)
        self.dr = (self.r_max - self.r_min) / max(1, spec.n_r - 1)
        self.d_ang = spec.d_ang_rad

        # Precompute Cartesian (x, y) of every polar cell center (n_r, n_ang)
        r_grid = spec.r_centers[:, None]          # (n_r, 1)
        a_grid = spec.ang_centers[None, :]        # (1, n_ang)
        self._cell_x = (r_grid * np.sin(a_grid)).astype(np.float32)
        self._cell_y = (r_grid * np.cos(a_grid)).astype(np.float32)

    def shift_polar_map(
        self,
        allo_map: np.ndarray,
        dx_w: float,
        dy_w: float,
    ) -> np.ndarray:
        """Shift an allocentric polar sheet `(n_r, n_ang)` for body motion `(dx_w, dy_w)`."""
        n_r, n_ang = self.spec.n_r, self.spec.n_ang
        if abs(dx_w) < 1e-6 and abs(dy_w) < 1e-6:
            return allo_map.copy()

        # Backward warp: where did future cell (x', y') come from in the current map?
        x_src = self._cell_x + float(dx_w)
        y_src = self._cell_y + float(dy_w)
        r_src = np.hypot(x_src, y_src)
        phi_src = np.arctan2(x_src, y_src)  # [-pi, pi]

        # Continuous radial and angular indices
        r_f = (r_src - self.r_min) / self.dr
        a_f = (phi_src + math.pi) / self.d_ang  # [0, n_ang]

        valid = (r_f >= 0.0) & (r_f <= float(n_r - 1))
        r0 = np.clip(np.floor(r_f).astype(np.int32), 0, n_r - 2)
        r1 = r0 + 1
        wr = np.clip(r_f - r0, 0.0, 1.0)

        a0 = np.floor(a_f).astype(np.int32) % n_ang
        a1 = (a0 + 1) % n_ang
        wa = a_f - np.floor(a_f)

        v00 = allo_map[r0, a0]
        v01 = allo_map[r0, a1]
        v10 = allo_map[r1, a0]
        v11 = allo_map[r1, a1]

        out = (
            (1.0 - wr) * (1.0 - wa) * v00
            + (1.0 - wr) * wa * v01
            + wr * (1.0 - wa) * v10
            + wr * wa * v11
        )
        out = np.where(valid, out, 0.0)
        return out.astype(np.float32)

    def shift_multi_channel(
        self,
        allo_stack: np.ndarray,
        dx_w: float,
        dy_w: float,
    ) -> np.ndarray:
        """Shift a stack of allocentric polar maps `(C, n_r, n_ang)`."""
        return np.stack([self.shift_polar_map(allo_stack[c], dx_w, dy_w) for c in range(allo_stack.shape[0])], axis=0)


class BBBEgoAlloStep4(BBBEgoAlloStep3b):
    """Step 4 Complete Circuit: Remembering the Past + Imagining the Future.

    Adds `TranslationalVelocityGate` and non-destructive top-down mental
    navigation (`imagine_future_pose`) on top of Step 3b:
      - Never mutates live `PW`, `HD`, `BVCs`, or `PR` (runs on a clean copy).
      - Shifts allocentric `BVCs` and `PR` object channels by `(-dx_w, -dy_w)`
        for any planned body step `(dx_w, dy_w)` (or velocity `v * dt`).
      - Advances a shadow copy of the `HD` ring attractor by planned turn
        `delta_hd_rad` (or directly to `target_hd_rad`).
      - Projects the shifted allocentric scene top-down through `RSC` into an
        imagined `PW` view — predicting future wall distances, future object
        positions, line-of-sight visibility vs. wall occlusion, and whether the
        planned spot is collision-free BEFORE moving!
    """

    def __init__(
        self,
        spec: PolarGridSpec | None = None,
        object_names: tuple[str, ...] = ("box", "cylinder", "sphere", "capsule"),
        n_hd: int = 72,
        max_places: int = 32,
        write_alpha: float = 0.65,
        use_visual_anchor: bool = True,
        vis_anchor_gain: float = 0.65,
        use_pr_for_hd_anchor: bool = True,
    ):
        super().__init__(
            spec=spec,
            object_names=object_names,
            n_hd=n_hd,
            max_places=max_places,
            write_alpha=write_alpha,
            use_visual_anchor=use_visual_anchor,
            vis_anchor_gain=vis_anchor_gain,
            use_pr_for_hd_anchor=use_pr_for_hd_anchor,
        )
        self.trans_gate = TranslationalVelocityGate(self.spec)

    def _check_path_clearance(
        self,
        dx_w: float,
        dy_w: float,
        clearance_m: float = 0.14,
        wall_thresh: float = 0.42,
    ) -> bool:
        """Check whether the straight-line step (0,0) -> (dx_w, dy_w) stays clear of BVC walls."""
        dist = math.hypot(dx_w, dy_w)
        n_samples = max(4, int(math.ceil(dist / 0.04)) + 1)
        wall_cells = np.nonzero(self.bvc.activity >= wall_thresh)
        if wall_cells[0].size == 0:
            return True
        wx = self.trans_gate._cell_x[wall_cells]
        wy = self.trans_gate._cell_y[wall_cells]
        for k in range(1, n_samples + 1):
            t = k / float(n_samples)
            px, py = t * dx_w, t * dy_w
            if float(np.min(np.hypot(wx - px, wy - py))) < clearance_m:
                return False
        return True

    def imagine_future_pose(
        self,
        dx_w: float,
        dy_w: float,
        target_hd_rad: float | None = None,
        delta_hd_rad: float = 0.0,
        use_translation_gate: bool = True,
        wall_thresh: float = 0.42,
    ) -> dict[str, object]:
        """Non-destructive mental navigation rollout to future pose `(dx_w, dy_w, hd')`.

        Args:
            dx_w, dy_w: Planned allocentric translation in meters (+X East, +Y North).
            target_hd_rad: If given, imagine facing this compass heading; otherwise
                advance a shadow copy of the HD ring attractor by `delta_hd_rad`.
            use_translation_gate: Set False for the Step 3b rotate-only ablation baseline.

        Returns:
            Dict with imagined `pw_walls`, `pw_objects`, `object_predictions`
            (egocentric polar + predicted FOV visibility & wall occlusion),
            `path_clear`, and `imagined_hd_rad`.
        """
        # 1) Shadow HD ring rotation (never mutates live `self.hd_ring`!)
        if target_hd_rad is not None:
            hd_imag = float(wrap_pi(target_hd_rad))
        else:
            shadow_hd = HeadDirectionRingAttractor(n_hd=self.hd_ring.n_hd, sigma_bump_deg=11.0)
            shadow_hd.activity = self.hd_ring.activity.copy()
            if abs(delta_hd_rad) > 1e-6:
                shadow_hd.step(omega_rad_s=float(delta_hd_rad), dt_s=1.0, n_substeps=20)
            hd_imag = shadow_hd.decode_angle()

        d = wrap_pi(self.spec.ang_centers - hd_imag)
        hd_rsc = np.exp(-0.5 * (d / math.radians(3.5)) ** 2).astype(np.float32)
        hd_rsc /= float(hd_rsc.sum()) + 1e-8

        # 2) Translational Velocity Gating on allocentric BVCs + PR (shadow copies!)
        if use_translation_gate:
            bvc_shifted = self.trans_gate.shift_polar_map(self.bvc.activity, dx_w, dy_w)
            obj_shifted = self.trans_gate.shift_multi_channel(self.pr.bvc_obj, dx_w, dy_w)
        else:
            bvc_shifted = self.bvc.activity.copy()
            obj_shifted = self.pr.bvc_obj.copy()

        # 3) Top-down RSC projection into imagined egocentric Parietal Window (PW)
        pw_walls_imag = self.rsc.allo_to_ego(bvc_shifted, hd_rsc)
        wall_rays_imag = self.extract_ray_distances(pw_walls_imag, thresh=wall_thresh)

        pw_objs_imag = np.zeros_like(self.pr.pw_obj)
        obj_preds: dict[str, dict[str, object]] = {}
        for idx, name in enumerate(self.pr.object_names):
            allo_gated = self.pr.pr_activity[idx] * obj_shifted[idx]
            pw_c = self.rsc.allo_to_ego(allo_gated, hd_rsc)
            pw_objs_imag[idx] = pw_c
            peak = self.pr.decode_polar_peak(pw_c, thresh=0.20)
            if peak is None:
                obj_preds[name] = {
                    "ego_polar": None,
                    "in_fov": False,
                    "occluded_by_wall": False,
                    "visible_in_future": False,
                }
            else:
                r_est, b_est = peak
                in_fov = abs(b_est) <= self.spec.half_fov_rad
                # Check imagined line-of-sight against imagined wall ray at bearing b_est!
                ang_bin = int(np.argmin(np.abs(wrap_pi(self.spec.ang_centers - b_est))))
                w_ray = float(wall_rays_imag[ang_bin])
                occluded = (not math.isnan(w_ray)) and (w_ray < r_est - 0.08)
                obj_preds[name] = {
                    "ego_polar": (r_est, b_est),
                    "in_fov": bool(in_fov),
                    "occluded_by_wall": bool(occluded),
                    "visible_in_future": bool(in_fov and not occluded),
                }

        return {
            "imagined_hd_rad": hd_imag,
            "bvc_shifted": bvc_shifted,
            "pw_walls": pw_walls_imag,
            "pw_objects": pw_objs_imag,
            "wall_rays_m": wall_rays_imag,
            "object_predictions": obj_preds,
            "path_clear": self._check_path_clearance(dx_w, dy_w, clearance_m=0.14, wall_thresh=wall_thresh),
        }




