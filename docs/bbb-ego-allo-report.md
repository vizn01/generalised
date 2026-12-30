# Neural Ego↔Allo Spatial Memory & Mental Navigation (Byrne, Becker & Burgess 2007)

I implemented and incrementally benchmarked the **Byrne, Becker & Burgess (2007)** egocentric-to-allocentric spatial memory and imagery circuit in MuJoCo stereo RGB arenas — adding one neural mechanism per step and verifying each addition against the previous stage.

Every benchmark in this release runs with **zero ground-truth depth**, **zero ground-truth object positions**, and **zero ground-truth wall boxes** at test time. The fast visual front-end uses calibrated Left-Right Consistency (LRC) stereo RGB (`perception/world_state_v2.py`) and mutually exclusive semantic prototypes so 20–30 randomized MuJoCo arenas finish in ~20–30 seconds on an Apple M2 CPU.

- **Core module:** [`perception/bbb_ego_allo.py`](../perception/bbb_ego_allo.py)
- **Step benchmarks:** [`bbb_step1_pw_rsc_bvc.py`](../experiments/bbb_step1_pw_rsc_bvc.py), [`bbb_step2_hd_ring_attractor.py`](../experiments/bbb_step2_hd_ring_attractor.py), [`bbb_step3a_bvc_pr.py`](../experiments/bbb_step3a_bvc_pr.py), [`bbb_step3b_ca3_memory.py`](../experiments/bbb_step3b_ca3_memory.py), [`bbb_step4_mental_navigation.py`](../experiments/bbb_step4_mental_navigation.py), [`bbb_step5_active_vision.py`](../experiments/bbb_step5_active_vision.py)

---

## Architecture Overview

```mermaid
flowchart LR
    PW["Parietal Window (PW)<br/>Egocentric polar (r, θ_ego)"] <-->|"Bottom-up / Top-down<br/>+ Translational Velocity Gate"| RSC["Retrosplenial Cortex (RSC)<br/>HD-modulated gain field"]
    HD["HD Ring Attractor<br/>72 neurons + visual anchor"] --> RSC
    RSC <--> BVC["Boundary Vector Cells (BVCs)<br/>Allocentric polar (r, φ_allo)"]
    BVC <--> PR["Perirhinal Cortex (PR)<br/>Object Identity binding"]
    BVC <--> CA3["CA3 Place Cells<br/>Hebbian autoassociative memory"]
    PR <--> CA3
```

---

## Step-by-Step Results

### Step 1 — `PW ↔ RSC(HD) ↔ BVCs`
24 randomized 360° MuJoCo arenas (288 stereo pairs, 96 held-out novel-heading recall queries) with angled walls, L-corners, and pillars ([JSON](../results/bbb-step1-pw-rsc-bvc.json)).

![Step 1 PW-RSC-BVC](../results/bbb-step1-pw-rsc-bvc.png)

| System | 360° Allo F1 | 360° Allo IoU | Novel-Heading Recall F1 | Novel-Heading Ray Err | Free-Space False Occ | Rotation Stability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ego_only_baseline` (single view) | 23.49% | 14.12% | 3.82% | 14.89 cm | 0.51% | — |
| `ws2_aabb_baseline` (axis-aligned boxes) | 66.43% | 49.90% | 59.49% | 13.59 cm | 2.33% | — |
| **`bbb_step1_pw_rsc_bvc`** | **68.15%** | **51.89%** | **79.09%** | **2.05 cm** | 2.82% | **0.18 cm** |

*Key findings:* Replacing `max` pooling with thresholded synaptic summation plus $(r/0.7)^2$ pinhole perspective-area compensation dropped false occupancy from `55.95% → 2.82%` and cut novel-heading boundary error **6.6×** vs. axis-aligned boxes (`13.59 → 2.05 cm`).

---

### Step 2 — Head Direction (`HD`) Ring Attractor + Visual Anchoring
20 randomized MuJoCo arenas over 3 full rotations (`1080°`, 36 steps) under biased, noisy gyroscope velocity (`bias = ±3.8°/step`, `noise = 3.5°/step`; no oracle compass after `t = 0`) ([JSON](../results/bbb-step2-hd-ring-attractor.json)).

![Step 2 HD Ring Attractor](../results/bbb-step2-hd-ring-attractor.png)

| System | Final HD Err | Mean HD Err | 360° Allo F1 | Top-Down Recall F1 | Novel-Heading Ray Err |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive_gyro_integration` | 137.41° | 68.67° | 15.66% | 15.24% | 17.61 cm |
| `hd_ring_attractor_dark` (no anchor) | 137.26° | 68.75° | 15.90% | 15.46% | 17.63 cm |
| `hd_ring_online_slam` (empty map + VOR bias) | 26.94° | 24.32° | 36.29% | 39.52% | 4.76 cm |
| **`hd_ring_familiar_arena` (`HD + BVC` anchor)** | **0.02°** | **0.51°** | **65.03%** | **73.11%** | **3.70 cm** |
| `oracle_hd_step1_ceiling` | 0.00° | 0.00° | 64.81% | 73.22% | 3.75 cm |

*Key findings:* A 4th-order asymmetric local shift kernel achieves `0.12°` noiseless path-integration error over `1080°`, while uncertainty-gated `PW × BVCs` visual anchoring plus online cerebellar VOR bias adaptation (`gyro_bias_est`) eliminates drift in familiar arenas (`0.51°` mean error, matching the noise-free ceiling).

---

### Step 3a — Perirhinal Object Identity (`PR`) ↔ `BVCs`
Dual MuJoCo benchmark with `5°` angular resolution (`72` bins) and geometry-only front-surface-to-center radius offset ([JSON](../results/bbb-step3a-bvc-pr.json)).

![Step 3a BVCs-PR](../results/bbb-step3a-bvc-pr.png)

- **Test A — Out-of-View Identity-Cued Spatial Recall (255 queries behind/beside robot):**
  - `step2_bvc_only`: `0.0%` recall
  - **`step3a_bvc_pr`**: **`100.0%`** recall, **`83.92%`** within `12 cm`, **`6.46 cm`** median position error, **`4.79°`** median bearing error *(improved from `70.2%` / `7.28 cm` / `5.86°` at `10°` bins)*.
- **Test B — Breaking 180° Room Symmetry (80 kidnapped-robot trials, 1 glance):**
  - `step2_bvc_only`: `18.75%` lock ($\le 20^\circ$), `5.0%` `180°` flips, `63.68°` mean error
  - **`step3a_bvc_pr`**: **`85.0%`** lock ($\le 20^\circ$), **`0.0%`** `180°` flips, **`9.51°`** mean error *(improved from `65.0%` / `14.41°` at `10°` bins)*.

---

### Step 3b — Hippocampal `CA3` Place-Cell Recurrent Attractor ("Remembering the Past")
5 memory banks × 6 distinct MuJoCo rooms (`30` rooms, `120` partial-cue trials, `360` unseen-object queries). Working memory (`BVCs`, `PR`) is wiped completely and the system receives **one `56°` stereo glance** (~15% of walls, 1 object visible) ([JSON](../results/bbb-step3b-ca3-memory.json)).

![Step 3b CA3 Memory](../results/bbb-step3b-ca3-memory.png)

| Metric | Step 3a (No `CA3`) | **Step 3b (`CA3` Attractor)** |
| --- | ---: | ---: |
| Room Recognition (6 rooms) | 16.67% (chance) | **95.00%** |
| Unseen 85% Wall Reconstruction F1 | 0.00% | **58.97%** |
| Unseen Object Recall Rate | 0.00% | **99.17%** |
| Unseen Object Within 12 cm | 0.00% | **71.11%** |
| Unseen Object Median Pos / Bearing Err | — | **7.96 cm / 6.03°** |

---

### Step 4 — Translational Velocity Gating + Mental Navigation ("Imagining the Future")
80 unvisited future poses `30–40 cm` away + 120 planned collision/clearance moves. Non-destructive shadow rollout runs in **`1.62 ms/pose`** on CPU ([JSON](../results/bbb-step4-mental-navigation.json)).

![Step 4 Mental Navigation](../results/bbb-step4-mental-navigation.png)

| Metric | Step 3b (Rotate Only) | **Step 4 (Mental Navigation)** |
| --- | ---: | ---: |
| Future Wall Map F1 | 8.18% | **63.72%** |
| Future Wall Ray Error | 25.01 cm | **2.68 cm** |
| Future Object Position Error | 35.08 cm | **6.35 cm** |
| Future Object Bearing Error | 19.90° | **4.08°** |
| Future Object Within 15 cm | 0.94% | **84.69%** |
| Future Object FOV Visibility Acc | 91.56% | **95.62%** |
| Imagined Path Safety (120 moves) | — | **100.0%** (100% collision recall) |

---

### Step 5 — Closed-Loop Active Vision ("Remember → Imagine → Move → See")
24 occluded MuJoCo arenas where the target sits strictly behind a `0.31 m` tall barrier wall (`max_start_target_stereo_pts = 0` in every episode). From one occluded glance, the agent remembers the room via `CA3` (with occlusion-aware memory preservation behind the wall), mentally evaluates `16` flanking peek poses (`25.47 ms/arena`), moves to the safest unoccluded pose, and verifies visibility in real MuJoCo stereo ([JSON](../results/bbb-step5-active-vision.json)).

![Step 5 Active Vision](../results/bbb-step5-active-vision.png)

| System | Wall Collision Rate | Target Revealed (Real Stereo) | Safe + Revealed Success | Imagined vs. Real Obj Err |
| --- | ---: | ---: | ---: | ---: |
| `random_peek_baseline` | 8.33% | 54.17% | 50.00% | — |
| `step3b_direct_no_imagine` (`CA3` only) | 100.00% | 0.00% | 0.00% | — |
| **`step5_full_bbb_active_vision`** | **0.00%** | **95.83%** | **95.83%** | **2.75 cm** |

---

## Known Limitations & Next Steps
- The current visual front-end in Steps 1–5 uses fast LRC stereo + semantic color prototypes; plugging in the frozen multi-layer ViT (`DINOv2`/`DINOv3`/`SigLIP2`) readout is queued for real-world scenes.
- `PW`, `HD`, `RSC`, `BVCs`, `PR`, and `TranslationalVelocityGate` are currently hand-structured NumPy matrices (while `CA3` learns one-shot via Hebbian outer products). Every operation is differentiable and ready for a PyTorch port.
- Dynamic-world staleness invalidation (bumping a `state_version` counter on live prediction error during imagination), cluttered-table two-layer working memory, and a learned continuous Action Expert + forward prediction model are the next milestones.
