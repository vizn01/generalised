# Technical Report: WorldState v2 — Kahneman Object Files + Dual Ego↔Allo + Intuitive Physics

**Project:** Generalised (independent solo research)  
**Core question:** How should a robot represent a 3D scene from raw calibrated stereo RGB so that a downstream reasoning model (`Qwen/Qwen3-4B`) can accurately count duplicate instances, handle unknown obstacles, judge physical graspability, understand vertical stacking (`ON_TOP_OF`), and predict dynamic collisions?

---

## 1. Diagnosis: What Failed in `WorldState v1` (`46.9%` vs. `87.5%` Oracle)

On an **8-axis architecture-independent MuJoCo 3D diagnostic** ([experiments/embodied_diagnostic.py](../experiments/embodied_diagnostic.py), `32` physics-grounded tasks across 8 axes, zero test-time GT), `WorldState v1` (closed-set class-keyed `EgoAlloSceneGraph`) improved over a single-frame baseline (`28.1% → 46.9%`) on metric 3D, memory, and OOD visual stress, but collapsed on four structural blind spots:

1. **Multi-instance counting (`25%`):** Keying slots by semantic class merged two identical boxes into one phantom centroid.
2. **Physical affordances & unknown obstacles (`25%`):** A closed-set 4-class head erased or misclassified unseen walls/slabs and reported no metric 3D bounding-box width.
3. **Vertical stacking (`25%`):** Only 2D horizontal edges (`LEFT_OF`, `WEST_OF`, `NEAR`) existed—no `ON_TOP_OF` support relations.
4. **Dynamic motion & collisions (`0%`):** Velocities weren't exposed, and even with Oracle GT, `Qwen3-4B` dropped to `50%` trying to compute 3D collision intersections in text tokens.

---

## 2. Architecture: `WorldState v2` (Kahneman Object Files + Geometry-First 3D)

Implemented in [perception/world_state_v2.py](../perception/world_state_v2.py), grounding the **Byrne, Becker & Burgess (2007)** `Ego ↔ RSC ↔ Allo` spatial backbone with **Kahneman, Treisman & Gibbs (1992)** Object-File principles:

1. **Spatial Indexing First, Semantic Naming Second:** Calibrated stereo RGB with strict **Left-Right Consistency (LRC)** discovers every physical 3D cluster standing above the tabletop (`z > 2 cm`) first—whether known or unseen—and splits touching stacked objects along JBU semantic boundaries.
2. **Open-Set Attribute Binding & Metric 3D Bounds:** Each 3D cluster is compared against self-calibrated per-class prototype similarity floors; unrecognized solid bodies remain real obstacles (`unknown_obstacle`) with metric `size_xyz_m`, `z_bounds_m`, and `min_grasp_width_m`.
3. **Correspondence → Reviewing → Impletion:** Persistent `ObjectFileV2` slots are keyed by unique `track_id`, matched in 3D via predicted motion ($\hat{\mathbf{p}}_t = \mathbf{p}_{t-1} + \mathbf{v}_{t-1}\Delta t$), accumulate class votes across frames, and survive occlusions/camera pans in `dormant_memory`.
4. **3D Support Graph & Intuitive Physics Rollout:** Computes `ON_TOP_OF` edges from 3D bounding boxes and runs a 1.5s forward collision rollout directly inside the world model.

---

## 3. Results: `WorldState v1` vs. `WorldState v2` vs. `Oracle GT`

### 3.1 End-to-End with `SigLIP2 So400m` + `Qwen/Qwen3-4B` (Colab T4, 32 Independent Tasks)

![WorldState v1 vs v2 vs Oracle Chart](../results/embodied-diagnostic-v2-chart.png)

| Axis | Baseline Single-Frame | `WorldState v1` | **`WorldState v2` (Kahneman)** | `Oracle GT` | `v2` Gain vs `v1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1_metric_3d_spatial` | 50.0% | 50.0% | **100.0%** | 100.0% | +50.0 pp |
| `2_memory_and_occlusion` | 25.0% | 75.0% | **100.0%** | 100.0% | +25.0 pp |
| `3_multi_instance_counting` | 25.0% | 25.0% | **100.0%** | 100.0% | +75.0 pp |
| `4_dynamic_motion_physics` | 0.0% | 0.0% | **75.0%** | 50.0% | +75.0 pp |
| `5_vertical_stacking` | 25.0% | 25.0% | **75.0%** | 100.0% | +50.0 pp |
| `6_affordance_unknown_obs` | 25.0% | 25.0% | **100.0%** | 100.0% | +75.0 pp |
| `7_path_and_reachability` | 75.0% | 75.0% | 50.0% | 50.0% | -25.0 pp |
| `8_ood_visual_stress` | 25.0% | 100.0% | **100.0%** | 100.0% | +0.0 pp |
| **OVERALL** | **28.1%** (`9/32`) | **46.9%** (`15/32`) | **87.5%** (`28/32`) | **87.5%** (`28/32`) | **+40.6 pp** |

- **Zero truncations** on `WorldState v2` (`0` vs `1` on Oracle) and **`+25.0 pp` *above* Oracle GT** on Dynamic Motion (`75%` vs `50%`), because computing short-horizon collision rollouts inside the world model avoids LLM text-token arithmetic failures.

### 3.2 Local Deterministic World-State Verification (`DINOv2-S/14`, Apple M2 MPS, `36.2s`)

Running [experiments/test_world_state_v2.py](../experiments/test_world_state_v2.py) with a deterministic symbolic verifier (isolating perception from LLM variance):
- **`WorldState v1`:** `50.0%` (`16/32`)
- **`WorldState v2`:** **`96.9%` (`31/32`, `+46.9 pp`)**, median 3D error **`1.62–2.13 cm`** across all 8 axes, **`31/32`** exact instance counts.
- **The 1 remaining miss (`axis7_3`):** Exact MuJoCo segmentation confirms the 19 cm tall grey wall hides **100% (`0` pixels)** of the sphere behind it across all frames. `WorldState v2` localized the unknown wall at `28.5 cm` width (GT `28.0 cm`) and honestly abstained `UNKNOWN` for the unseen sphere (`31/31 = 100.0%` on every physically observable scene).

Raw JSONs: [world-state-v2-local.json](../results/world-state-v2-local.json) · [embodied-diagnostic-v2-summary.json](../results/embodied-diagnostic-v2-summary.json).

---

## 4. Honest Limitations

- **Constant-velocity physics rollout:** `predict_collisions()` assumes linear motion over `1.5 s`; accelerating, friction-braking, or bouncing objects require a damped/contact physics rollout (next layer).
- **Static camera observability:** When an opaque wall completely hides an object (`axis7_3`), passive perception rightly abstains—active viewpoint exploration is required to look behind occluders.
- **Synthetic tabletop scope:** Evaluated on MuJoCo tabletop scenes with clean table-plane height (`z = 0`).
