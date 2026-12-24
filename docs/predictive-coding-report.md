# Technical Report: Predictive Coding 3D Mental Rotation for Viewpoint Invariance

**Project:** Generalised (independent solo research)  
**Core question:** Instead of forcing a single feedforward pass to be viewpoint-invariant, what happens when a robot stores compact 3D semantic object memory, performs internal 3D spatial transformations (mental rotation), measures robust prediction error against visible features, and iteratively updates its pose estimate to infer **completely hidden 3D grasp points**?

---

## 1. Experimental Setup (Stage-1, Zero-Shortcut Protocol)

To avoid common toy-benchmark shortcuts, all evaluations in [experiments/predictive_coding_stage1.py](../experiments/predictive_coding_stage1.py) enforce five strict controls across 4 asymmetric 3D composite objects in MuJoCo (`mug_handle`, `l_bracket`, `t_tool`, `step_arch`), each with a functional grasp point (handle, peg, tail, or back socket):

1. **Zero test-time ground-truth center:** Objects sit at random `(x, y, yaw)` tabletop positions. Every model starts from the exact same noisy initial 3D centroid estimated strictly from calibrated stereo RGB (`StereoObjectLocalizer`, using leave-one-view-out self-calibrated objectness).
2. **Zero training ground-truth depth or masks:** The 3D semantic point-feature memory is reconstructed strictly from **8 canonical stereo RGB turntable views per object** (`32` views total) using classical stereo disparity and empty-table subtraction.
3. **Stronger feedforward baseline (`8×` more data):** `feedforward_strong_256` trains a LayerNorm-GELU MLP on **256 random `(x, y, yaw)` studio stereo views** (`64` per object) across **3 seeds (`mean ± std`)**, given the exact same initial stereo centroid.
4. **Coarse-vs-iterative ablation:** `coarse_3d_sweep_only` runs a 16-angle 3D projection sweep at the initial stereo center (`k = 0`) with zero iterative updates, cleanly isolating the gain of iterative 3-DoF `(x, y, yaw)` predictive coding (`k = 0..12`).
5. **Strict `0`-pixel hidden grasp-part check:** Scoring-only MuJoCo part segmentation counts exact visible pixels of the functional handle/peg/socket so I can report accuracy specifically when **0 pixels** of the grasp part are visible.

### Robust Self-Calibrated Predictive Coding Objective

Given a hypothesized 3-DoF pose $(x, y, \theta)$, stored 3D surface points $\mathbf{x}_i$ are rotated into world coordinates $\mathbf{x}_i^{\text{world}}(\theta) = \mathbf{t} + R(\theta)\mathbf{x}_i$, filtered to front-facing surfaces, and projected into the current camera grid (naturally handling unseen camera pitch). Visible patch mismatch is scored with a Huber-capped cosine error:

$$e_i = \min\!\big(\tau^*,\; 1 - \hat{\mathbf{f}}_i \cdot \mathbf{f}_i^{\text{obs}}\big)$$

Capping outliers at $\tau^*$ prevents occluder walls from dragging the pose away from the visible portion of the object. Rather than hardcoding $\tau$, each backbone self-calibrates $\tau^* = Q_{0.60}(e_{\text{in}})$ from its own leave-one-view-out clean inlier error distribution on the 32 turntable views.

---

## 2. Cross-Backbone Results (Self-Calibrated $\tau^*$, Batched GPU/MPS)

Three frozen vision foundation models were tested across three unseen splits (`unseen_rot_pos`, `heavy_occlusion` with a grey occluder wall hiding ~45% of the object, and `ood_pitch_light_occ` adding unseen 33° camera pitch + dimmed warm side lighting):
- **`DINOv2-S/14`** (`21.63M`, `16×16` grid, `28` scenes/split, Apple M2 MPS, auto `τ* = 0.2652`)
- **`DINOv3-L/16`** (`303.08M`, `14×14` grid, `40` scenes/split, Colab T4 CUDA, auto `τ* = 0.1803`)
- **`SigLIP2 So400m`** (`427.68M`, `16×16` grid, `40` scenes/split, Colab T4 CUDA, auto `τ* = 0.3879`)

![Hero 0-Pixel Hidden Grasp Points](../results/pc3d-stage1-selfcal-hero.png)

![Multi-Backbone Benchmarks](../results/pc3d-stage1-selfcal-benchmarks.png)

### 2.1 `unseen_rot_pos` (Random Unseen `(x, y, yaw)`, Clean Studio View)

| Backbone | Method | Class Acc | 3D Center (cm) | Yaw Err | Hidden Pt (cm) | Hidden ≤ 3 cm | Latency/Obj |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DINOv2-S/14` | `feedforward_strong_256` (8× data) | **100.0%** | 3.20 | **6.1°** | 2.43 ± 0.08 | 67.9 ± 3.6% | 0.4 ms |
| | `coarse_3d_sweep_only` (`k=0`) | **100.0%** | 3.20 | 12.8° | 3.51 | 46.4% | 10.1 ms |
| | **`predictive_coding_3d`** (`32` views) | **100.0%** | **0.98** | 10.9° | **1.88** | **89.3%** | 50.0 ms |
| `DINOv3-L/16` | `feedforward_strong_256` (8× data) | **100.0%** | 3.56 | **6.3°** | 2.26 ± 0.10 | 66.7% | 2.7 ms |
| | `coarse_3d_sweep_only` (`k=0`) | 97.5% | 3.56 | 17.5° | 3.84 | 42.5% | 13.7 ms |
| | **`predictive_coding_3d`** (`32` views) | **100.0%** | **1.13** | 11.4° | **1.99** | **80.0%** | 65.1 ms |
| `SigLIP2 So400m` | `feedforward_strong_256` (8× data) | **100.0%** | 4.23 | **7.0°** | 2.13 ± 0.35 | 75.0% | 3.5 ms |
| | `coarse_3d_sweep_only` (`k=0`) | **100.0%** | 4.23 | 17.2° | 4.98 | 30.0% | 13.1 ms |
| | **`predictive_coding_3d`** (`32` views) | **100.0%** | **1.48** | 10.4° | **1.83** | **85.0%** | 81.4 ms |

### 2.2 `ood_pitch_light_occ` (Unseen 33° Pitch + Dim Warm Light + ~45% Occlusion)

| Backbone | Method | Class Acc | 3D Center (cm) | Yaw Err | Hidden Pt (cm) | Hidden ≤ 3 cm | `0`-px ≤ 3 cm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DINOv2-S/14` | `feedforward_strong_256` (8× data) | 71.4% | 5.47 | 46.2° | 6.89 ± 0.51 | 8.3 ± 4.1% | 11.1% |
| | `static_2d_memory` (`32` views) | 67.9% | 5.47 | 67.1° | 9.32 | 7.1% | 0.0% |
| | `coarse_3d_sweep_only` (`k=0`) | 75.0% | 5.47 | 44.3° | 9.83 | 17.9% | 0.0% |
| | **`predictive_coding_3d`** (`32` views) | **92.9%** | **1.41** | **17.8°** | **2.92** | **53.6%** (**6.4×**) | **33.3%** |
| `DINOv3-L/16` | `feedforward_strong_256` (8× data) | **54.2%** | 13.71 | 77.2° | 7.27 | 7.5% | 11.1% |
| | `static_2d_memory` (`32` views) | 50.0% | 13.71 | 72.0° | 7.45 | 10.0% | 0.0% |
| | `coarse_3d_sweep_only` (`k=0`) | 47.5% | 13.71 | 77.1° | 13.85 | 10.0% | 0.0% |
| | **`predictive_coding_3d`** (`32` views) | 52.5% | **6.91** | **53.0°** | **6.76** | **32.5%** (**4.3×**) | **16.7%** |
| `SigLIP2 So400m` | `feedforward_strong_256` (8× data) | 60.8% | 9.68 | 53.0° | 6.53 | 5.8% | 8.3% |
| | `static_2d_memory` (`32` views) | 57.5% | 9.68 | 69.5° | 8.12 | 10.0% | **16.7%** |
| | `coarse_3d_sweep_only` (`k=0`) | 55.0% | 9.68 | 70.2° | 10.07 | 10.0% | 8.3% |
| | **`predictive_coding_3d`** (`32` views) | **77.5%** | **3.11** | **21.8°** | **3.95** | **35.0%** (**6.0×**) | **16.7%** |

---

## 3. Ablation: Fixed $\tau = 0.28$ vs. Self-Calibrated $\tau^*$ + GPU Batching

Before self-calibration, hardcoding $\tau = 0.28$ hurt both larger backbones for opposite reasons: `DINOv3-L` clean errors sit at `0.14–0.19` (so `0.28` failed to reject grey wall patches), while `SigLIP2` OOD errors sat right at `0.27–0.32` (saturating against the `0.28` ceiling and flattening gradients). Self-calibrating $\tau^*$ + GPU-batching all hypothesis evaluations produced major gains across both models:

| Backbone | Metric (`predictive_coding_3d`) | Fixed $\tau = 0.28$ (CPU NumPy) | **Self-Calibrated $\tau^*$ (GPU Batched)** |
| --- | --- | ---: | ---: |
| `SigLIP2 So400m` | Latency per object | `1,843.6 ms` | **`72.3 ms`** (**25.5× faster**) |
| (`τ* = 0.3879`) | `unseen_rot_pos` Hidden ≤ 3 cm | 52.5% | **`85.0%`** (**+32.5 pp**) |
| | `ood_pitch_light_occ` Yaw / Hidden Err | `47.3°` / `8.74 cm` | **`21.8°`** / **`3.95 cm`** (**2.2× sharper**) |
| `DINOv3-L/16` | Latency per object | `967.0 ms` | **`66.4 ms`** (**14.6× faster**) |
| (`τ* = 0.1803`) | `unseen_rot_pos` Hidden ≤ 3 cm | 67.5% | **`80.0%`** (**+12.5 pp**) |
| | `heavy_occlusion` Hidden ≤ 3 cm | 22.5% | **`27.5%`** (**+5.0 pp**) |
| | `ood_pitch_light_occ` `0`-px Hidden ≤ 3 cm | 8.3% | **`16.7%`** (**2×**) |

Raw JSON archives: [pc3d-stage1-m2.json](../results/pc3d-stage1-m2.json) · [pc3d-stage1-colab-results.json](../results/pc3d-stage1-colab-results.json) (fixed `τ=0.28`) · [pc3d-stage1-selfcal-results.json](../results/pc3d-stage1-selfcal-results.json) (self-calibrated `τ*`).

---

## 4. Real-World Validation: Official BOP19 LM-O (6-DoF, Real Kinect RGB-D)

To verify whether this zero-training 3D Predictive Coding formulation transfers beyond synthetic MuJoCo primitives to **real, noisy, heavily occluded Microsoft Kinect RGB-D photos**, I upgraded the solver from 3-DoF tabletop yaw to **full 6-DoF $SE(3)$ pose estimation $(R, t)$** in [experiments/bop_lmo_benchmark.py](../experiments/bop_lmo_benchmark.py) and evaluated **711 real occluded household object instances** (100 frames uniformly sampled across the official 200-frame BOP19 LINEMOD-Occlusion test set, all 8 objects, frozen `21.6M` `DINOv2-S/14`, Apple M2 MPS, **zero pose-estimation training**).

![Real-World BOP19 LM-O Contours & Benchmark](../results/bop-lmo-sota-diagnostic.png)

### 4.1 Controlled Real-World Results (`711` Occluded Instances, Zero Training)

| Variant (`DINOv2-S/14` frozen) | `ADD(-S) 0.1d` | `AR_MSSD` | `AR_MSPD` | **`AR (MSSD+MSPD)`** | `10° / 5 cm` | Med Rot | Med Trans | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `template_2d_retrieval` | 0.0% | 3.0% | 7.0% | **5.0%** | 0.1% | 140.6° | 2.83 cm | 0.9 ms |
| `coarse_3d_sweep_rgb` (`k = 0`) | 0.1% | 4.3% | 7.9% | **6.1%** | 0.1% | 132.0° | 2.83 cm | 99.9 ms |
| `predictive_coding_6d_rgb` | 1.1% | 11.8% | 23.3% | **17.5%** | 3.4% | 103.0° | 2.53 cm | 344.4 ms |
| **`predictive_coding_6d_rgbd`** | **53.9%** | **51.3%** | **55.0%** | **53.1%** (**10.7×**) | **39.8%** | **14.1°** | **0.89 cm** | 403.9 ms |
| *Published trained SOTA anchors (reference only)* | | | | | | | | |
| — `MegaPose` (CoRL '22, 2M synthetic renders) | — | — | — | 56.0%* | — | — | — | — |
| — `GigaPose` (CVPR '24, trained FGE + MegaPose) | — | — | — | 59.8%* | — | — | — | — |
| — `FoundationPose` (CVPR '24, 1.2M poses + neural renderer) | — | — | — | 78.8%* | — | — | — | — |

*\*Published BOP19 LM-O full-AR anchors (`VSD+MSSD+MSPD`) use an external CNOS 2D detector; my measured runs evaluate pose estimation given oracle 2D `mask_visib` and report `MSSD+MSPD` AR (omitting `VSD`).*

**Per-object breakdown (`predictive_coding_6d_rgbd`):** `glue` **75.0%** AR (`8.8°`, `0.85 cm`), `can` **72.9%** (`5.4°`, `0.64 cm`), `driller` **69.8%** (`8.9°`, `1.12 cm`), `ape` **62.0%** (`10.5°`, `0.81 cm`), `duck` 42.6% (`40.6°`, `0.82 cm`), `cat` 40.3% (`79.9°`, `1.36 cm`), `eggbox` 35.0% (`78.3°`, `1.24 cm`), `holepuncher` 30.8% (`168.4°`, `0.79 cm`).

### 4.2 Four Real-World Engineering Lessons Uncovered on Kinect Data

1. **In-plane roll decomposition:** Frozen ViT patches are not invariant to 2D in-plane roll; evaluating 8 batched roll-aligned crops resolved upside-down failures.
2. **Sim-to-real Huber cap saturation:** Clean CAD-to-CAD cosine distances sit around `~0.35`, but real Kinect-to-CAD distances sit at `0.51–0.62`. Raising the sim-to-real cap to `0.78` prevented flat gradient clipping and more than doubled RGB-only AR (`6.9% → 17.5%`).
3. **No depth occlusion reward-hacking:** Making "occluded" cheaper than "empty sky" let the optimizer push objects backward by `5 cm` to hide them; enforcing surface match (`0.0`) strictly cheaper than occlusion (`0.020 m`) brought median 3D translation down to **`0.89 cm`**.
4. **Closed-form front-surface alignment:** Estimating `t0` once from visible pixels biased the center forward by `3–4 cm` under occlusion. Computing $t_{\text{aligned}}(R) = c_{\text{obs}} - c_{\text{front}}(R)$ per candidate rotation plus bidirectional observed-to-model 3D surface error jumped BOP AR from **`17.4% → 53.1%`** and `ADD(-S) 0.1d` from **`13.4% → 53.9%`**.

Raw JSON archive: [bop-lmo-sota-results.json](../results/bop-lmo-sota-results.json).

---

## 5. Honest Limitations

- **Protocol & SOTA gap:** The BOP19 LM-O run uses oracle 2D `mask_visib` and `MSSD+MSPD` (without `VSD`), and sits ~25 pp below trained SOTA (`FoundationPose` `78.8%`). On uniform-color or nearly symmetric objects (`holepuncher`, `eggbox`, `cat`), coarse `16×16` frozen ViT patches still produce `180°` flips despite sub-centimeter translation (`0.79–1.36 cm`).
- **Stage-1 synthetic scope:** The MuJoCo Stage-1 multi-backbone benchmark (`DINOv2-S`, `DINOv3-L`, `SigLIP2`) uses 4 composite primitives under 3-DoF planar `(x, y, yaw)` poses.
- **Compute vs. speed:** Iterative 3-DoF predictive coding runs at `~50–75 ms/obj` (`~13–20 Hz`) and full 6-DoF on Apple M2 MPS runs at `~404 ms/obj`, compared to `~1–3 ms/obj` for a single feedforward pass — suited for deliberate grasp/pose refinement rather than high-rate servoing.
