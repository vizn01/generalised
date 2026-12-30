# Generalised

**Generalised** is an independent solo research project where I'm building and testing modular, neuroscience-inspired architectures for **general-purpose robots** — from perception and 3D pose estimation to object memory, spatial navigation, reasoning, and action. Every module is self-contained: its code, report, experiments, notebooks, and saved results live together in one folder.

---

## Modules at a Glance

Each folder below answers one specific question and includes its own `README.md`, full `report.md`, runnable code, and saved JSON/PNG results:

| Module | Release | Core Question | Headline Result |
| --- | :---: | --- | --- |
| **[`perception/`](perception/)** | `v1.0` | How to extract sharp spatial geometry *and* OOD-invariant semantics from one frozen ViT pass? | `SigLIP So400m` OOD mIoU `66.7% → 76.4%`; JBU pixel mIoU **`86.1%`**, det F1 **`99.2–100.0%`** |
| **[`predictive_coding/`](predictive_coding/)** | `v1.1–v1.2` | How to recover occluded 3D/6-DoF pose and hidden grasp points with zero pose training? | MuJoCo `PC-3D` `≤ 3 cm` `5.8% → 35.0%` (`8×` less data); real **`BOP19 LM-O`** `53.9%` `ADD(-S) 0.1d`, `53.1%` `AR` |
| **[`world_state/`](world_state/)** | `v1.2` | How to represent dynamic 3D scenes for reasoning (duplicates, unknown obstacles, stacking, collisions)? | `Qwen3-4B` 8-axis suite: `46.9% →` **`87.5%`** (matches Oracle GT); deterministic **`96.9%`** (`31/32`) |
| **[`spatial_memory/`](spatial_memory/)** | `v1.3` | How to remember hidden rooms, maintain heading, imagine future views, and move to see occluded targets? | `BBB (2007)` active vision under `0 px` start occlusion: **`95.8%`** success, **`0.0%`** collisions |

---

## Repository Layout

```text
generalised/
├── README.md
├── LICENSE                 # Apache-2.0
├── requirements.txt
├── perception/             # v1.0 — Stereo baselines + parallel ViT + top-down gate + JBU
│   ├── README.md · report.md
│   ├── stereo.py · hierarchy.py · module1_p01b.py · stereo_stream.py
│   ├── experiments/        # ch02_real_backbone.py · ch02_pixel_sharp.py
│   ├── notebooks/          # p02_ours_vs_siglip_pi.ipynb
│   └── results/            # JSON metrics & diagnostic PNGs
├── predictive_coding/      # v1.1–v1.2 — 3D (MuJoCo) & 6-DoF (real BOP19 LM-O)
│   ├── README.md · report.md
│   ├── predictive_coding_stage1.py · bop_lmo_benchmark.py
│   ├── notebooks/          # predictive_coding_stage1_colab.ipynb
│   └── results/
├── world_state/            # v1.2 — Kahneman Object Files + Ego↔Allo v1 + 8-Axis Diagnostic
│   ├── README.md · report.md
│   ├── world_state.py · module3_p03b.py · ego_allo.py · world_state_v2.py
│   ├── embodied_diagnostic.py · test_world_state_v2.py
│   ├── notebooks/          # embodied_diagnostic_qwen3_v2.ipynb
│   └── results/
└── spatial_memory/         # v1.3 — BBB (2007) Neural Ego↔Allo, HD Ring, CA3 & Active Vision
    ├── README.md · report.md
    ├── bbb_ego_allo.py
    ├── experiments/        # bbb_step1_pw_rsc_bvc.py ... bbb_step5_active_vision.py
    └── results/
```

---

## How the Modules Fit Together

```mermaid
flowchart LR
    RGB["Calibrated Stereo RGB"] --> P["perception/<br/>Frozen ViT parallel [early, mid, late]<br/>+ top-down gate + JBU + LRC stereo"]
    P --> WS["world_state/<br/>Kahneman Object Files (v2)<br/>+ ON_TOP_OF + 1.5s rollout"]
    P --> PC["predictive_coding/<br/>3D/6-DoF iterative refinement<br/>(hidden grasp points)"]
    P --> SM["spatial_memory/<br/>BBB (2007) PW ↔ RSC(HD)<br/>↔ [BVCs ↔ PR ↔ CA3]"]
    WS --> R["Reasoning & Planning<br/>(next: learned action expert)"]
    PC --> R
    SM --> R
```

---

## Headline Results

### 1. [`perception/`](perception/) — Parallel ViT + Top-Down Gate + JBU (`v1.0`)

Benchmarked across identical textured MuJoCo 3D stereo splits (`train=60`, `val_id=30`, `test_ood=30`, `5` probe seeds, Colab T4 GPU). Full tables and `P00`–`P02a` ablations in [perception/report.md](perception/report.md).

![OOD Benchmark Charts](perception/results/p02-ours-vs-siglip-charts.png)

| Split | Variant | Patch mIoU | Object Cls | Mono Depth | Stereo 3D | Stereo ≤ 10 cm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `test_ood` | `classical_rgb` (15-dim) | 76.0 ± 0.9% | 89.0 ± 0.5% | 6.75 cm | 7.73 ± 0.41 cm | 65.3% |
| `test_ood` | `siglip_so400m_last` (`π0`/`π0.5` encoder readout) | 66.7 ± 0.8% | 91.1 ± 0.2% | 3.40 cm | 8.36 ± 0.16 cm | 63.7% |
| `test_ood` | **`siglip_so400m_parallel_gated`** | **76.4 ± 0.4%** | **92.6 ± 0.2%** | **2.85 cm** | **6.95 ± 0.15 cm** | 71.0% |
| `test_ood` | `dinov2_large_last` | 59.2 ± 1.0% | 89.8 ± 0.2% | 3.30 cm | 7.38 ± 0.76 cm | 67.7% |
| `test_ood` | **`dinov2_large_parallel_gated`** | 68.0 ± 0.8% | 89.6 ± 0.2% | 3.28 cm | 7.23 ± 0.37 cm | **71.8%** |

**Exact `224×224` pixel-sharp upsampling (Nearest → JBU, `test_ood`):**

![OOD Pixel-Sharp Masks](perception/results/p02-ours-vs-siglip-masks.png)

| Backbone (Parallel + Gate) | Pixel mIoU | Boundary F1 (2 px) | Det F1@0.50 |
| --- | ---: | ---: | ---: |
| `siglip_so400m` | `53.8%` → **`86.1%`** (`+32.3 pp`) | `46.1%` → **`92.3%`** (`+46.2 pp`) | `68.3%` → **`99.2%`** |
| `dinov2_large` | `50.2%` → **`85.6%`** (`+35.4 pp`) | `44.4%` → **`90.9%`** (`+46.5 pp`) | `55.8%` → **`100.0%`** |

First-principles stereo progression: `P00` (`stereo.py`) shows visible-centroid triangulation degrades from `3.83 → 43.14 cm` under occlusion; `P01a/b` reaches `100.0%` ID on same-color occlusion via parallel specialists + seam binding; `P02a` (edge-aware SGM + LRC) cuts pixel `bad>2px` from `70.1% → 0.1%` and same-color far 3D error `46.17 → 7.64 cm`; `P02-Real` (`DINOv2-S/14`) recovers OOD mIoU from `41.0% → 68.2%` via top-down B11 gating.

---

### 2. [`predictive_coding/`](predictive_coding/) — 3D & 6-DoF Predictive Coding (`v1.1–v1.2`)

Stores a compact 3D memory of frozen ViT features and iteratively refines pose using a Huber-capped error so occluders are ignored instead of corrupting the estimate. Full write-up in [predictive_coding/report.md](predictive_coding/report.md).

**A. MuJoCo `PC-3D` (8 stereo views/obj vs. `FF256` 64 views/obj = 8× more data):**

![PC-3D Hidden Grasp Points](predictive_coding/results/pc3d-stage1-selfcal-hero.png)

| Backbone (`ood_pitch_light_occ`) | Cls acc (`FF256` → **`PC-3D`**) | Center XY | Yaw | Hidden 3D | Within 3 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SigLIP2` | 60.8% → **77.5%** | 9.68 → **3.11 cm** | 53.0° → **21.8°** | 6.53 → **3.95 cm** | 5.8% → **35.0%** |
| `DINOv3-L` | **54.2%** → 52.5% | 13.71 → **6.91 cm** | 77.2° → **53.0°** | 7.27 → **6.76 cm** | 7.5% → **32.5%** |

**B. Real-World `BOP19 LM-O` (711 occluded Kinect RGB-D instances, zero pose training, frozen `DINOv2-S/14`):**

![BOP19 LM-O Diagnostic](predictive_coding/results/bop-lmo-sota-diagnostic.png)

| Variant | `ADD(-S) 0.1d` | `AR (MSSD+MSPD)` | Med Rot | Med Trans | Speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `template_2d_retrieval` | 0.0% | 5.0% | 140.6° | 2.83 cm | **0.9 ms** |
| `coarse_3d_sweep_rgb` (`k=0`) | 0.1% | 6.1% | 132.0° | 2.83 cm | 99.9 ms |
| `predictive_coding_6d_rgb` | 1.1% | 17.5% | 103.0° | 2.53 cm | 344.4 ms |
| **`predictive_coding_6d_rgbd`** | **53.9%** | **53.1%** | **14.1°** | **0.89 cm** | 403.9 ms |

---

### 3. [`world_state/`](world_state/) — Kahneman Object Files & 8-Axis Diagnostic (`v1.2`)

Replaces class-keyed object slots (`WorldState v1`) with geometry-first `ObjectFileV2` slots (`track_id` first, semantic label as attribute, open-set `unknown_obstacle`, metric 3D bounds, `ON_TOP_OF` support, and `1.5 s` physics collision rollout). Full write-up in [world_state/report.md](world_state/report.md).

![WorldState v1 vs v2 vs Oracle](world_state/results/embodied-diagnostic-v2-chart.png)

| Suite | Baseline | `WorldState v1` | **`WorldState v2` (Kahneman)** | `Oracle GT` |
| --- | ---: | ---: | ---: | ---: |
| `SigLIP2 So400m` + `Qwen/Qwen3-4B` (32 tasks, Colab T4) | 28.1% (`9/32`) | 46.9% (`15/32`) | **87.5%** (`28/32`) | 87.5% (`28/32`) |
| Local deterministic verifier (`DINOv2-S/14`, M2 MPS) | — | 50.0% (`16/32`) | **96.9%** (`31/32`) | — |

The single deterministic miss (`axis7_3`) is a `0`-pixel completely hidden object behind a `19 cm` wall where `WorldState v2` correctly abstains `UNKNOWN`.

---

### 4. [`spatial_memory/`](spatial_memory/) — BBB (2007) Neural Ego↔Allo & Active Vision (`v1.3`)

Incremental 5-step implementation of **Byrne, Becker & Burgess (2007)**: `PW ↔ RSC(HD) ↔ [BVCs ↔ PR ↔ CA3]` + translational velocity gating, tested with zero test-time ground-truth depth or object poses. Full write-up in [spatial_memory/report.md](spatial_memory/report.md).

![Step 5 Active Vision](spatial_memory/results/bbb-step5-active-vision.png)

| Step | Mechanism | Headline Result |
| --- | --- | --- |
| **Step 1** | `PW ↔ RSC(HD) ↔ BVCs` | `68.15%` 360° Allo F1, `79.09%` novel-heading F1, **`2.05 cm`** ray error (`6.6×` better than AABB); false occ `55.95% → 2.82%` |
| **Step 2** | `HD` Ring Attractor + visual anchor | **`0.02°`** final / **`0.51°`** mean heading error in familiar arenas (vs. `137.41°` dead reckoning, `26.94°` online SLAM) |
| **Step 3a** | `PR ↔ BVCs` object identity | **`100.0%`** out-of-view recall (`6.46 cm` med); **`85.0%`** 180° symmetry lock (**`0.0%`** flips) |
| **Step 3b** | `CA3` recurrent attractor | **`95.00%`** room recognition from 1 glance; **`99.17%`** unseen-object recall |
| **Step 4** | Translational velocity gating | `63.72%` future wall F1 (**`2.68 cm`** ray err); **`100.0%`** imagined path safety (`1.62 ms/pose`) |
| **Step 5** | Closed-loop active vision (`0 px` start occlusion) | **`95.83%`** safe + revealed success (**`0.00%`** collisions, **`2.75 cm`** imagined vs. real error) |

---

## Honest Scope & Limitations

- **Perception-only vs. full VLA:** The `SigLIP So400m` comparison evaluates the open vision-encoder readout (`last` layer vs. `parallel_gated`), **not** full fine-tuned `π0`/`π0.5`/`π1` VLA policies (`π1` weights are closed-source).
- **Probe capacity:** `*_parallel_gated` variants use a `3×` wider linear probe input (`3C` vs. `C`) plus an extra FG/BG gate head; [perception/report.md](perception/report.md) includes the `dinov2_last_b11_gated` control to isolate the gate effect.
- **BOP19 LM-O fairness:** Evaluated with oracle 2D `mask_visib` and `MSSD+MSPD` AR on 100 uniformly sampled frames (vs. published `FoundationPose: 78.8%` full AR incl. `VSD` + `CNOS`). Main failure mode: 180° flips on uniform-color / near-symmetric shapes.
- **Simulation & static-world scope:** MuJoCo suites use clean tabletop/arena setups. `WorldState v2` rollouts assume constant linear velocity, and `spatial_memory/` Steps 1–5 currently use fast LRC stereo + color prototypes (ViT feature integration and PyTorch port are next).

---

## Quick Start

```sh
git clone https://github.com/vizn01/generalised.git
cd generalised
pip install -r requirements.txt

# 1. Perception — P00 baseline (stdlib only) + frozen DINOv2-S/14
python3 -m perception.stereo --seed 7 --scenes 120 --baseline-m 0.12 | diff -u perception/results/stereo-baseline.json -
python3 -m perception.experiments.ch02_real_backbone --train-scenes 60 --eval-scenes 30 --seeds 5

# 2. Predictive Coding — MuJoCo Stage-1 & real BOP19 LM-O
python3 -m predictive_coding.predictive_coding_stage1 --backbone vit_so400m_patch14_siglip_224.v2_webli
python3 -m predictive_coding.bop_lmo_benchmark --data-dir /path/to/bop_lmo --max-frames 100

# 3. WorldState v2 — local deterministic 8-axis check (96.9%, 31/32)
python3 -m world_state.test_world_state_v2 --train-scenes 48

# 4. Spatial Memory (BBB 2007) — Step 5 closed-loop active vision
python3 -m spatial_memory.experiments.bbb_step5_active_vision
```

Colab T4 GPU notebooks live right inside their module folders:
- [`perception/notebooks/p02_ours_vs_siglip_pi.ipynb`](perception/notebooks/p02_ours_vs_siglip_pi.ipynb)
- [`predictive_coding/notebooks/predictive_coding_stage1_colab.ipynb`](predictive_coding/notebooks/predictive_coding_stage1_colab.ipynb)
- [`world_state/notebooks/embodied_diagnostic_qwen3_v2.ipynb`](world_state/notebooks/embodied_diagnostic_qwen3_v2.ipynb)

---

## License

Released under the [Apache-2.0 License](LICENSE).
