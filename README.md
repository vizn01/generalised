# Generalised

**Generalised** is an independent solo research project where I'm building and testing modular, neuroscience-inspired architectures for **general-purpose robots** — from perception and spatial understanding to memory, world modeling, attention, reasoning, and action. Each module is developed and benchmarked in controlled simulation before being released here.

> **Current release (v1.3 — Perception, Predictive Coding, WorldState v2 & Neural Ego↔Allo Spatial Memory):** Includes the reproducible perception benchmarks (`P00`–`P02-vs-Pi`), **3D & 6-DoF Predictive Coding** (`PC-3D` + real-world `BOP19 LM-O`), **WorldState v2** (Kahneman Object Files — **`87.5%`** end-to-end with `Qwen3-4B`, matching Oracle GT), and the complete 5-step **Byrne, Becker & Burgess (2007) Neural Ego↔Allo Architecture** (`PW ↔ RSC(HD) ↔ [BVCs ↔ PR ↔ CA3]` + Translational Velocity Gating — **`95.8%`** closed-loop active vision under strict `0 px` start occlusion with **`0.0%`** collisions). Additional modules (learned continuous action expert, forward prediction error, and cluttered-table scaling) will be published here as they reach verified milestones.

### Quick Links — Latest: Neural Ego↔Allo Spatial Memory & Mental Navigation (`BBB 2007`)
- **BBB (2007) Ego↔Allo report:** [docs/bbb-ego-allo-report.md](docs/bbb-ego-allo-report.md) · **Core module:** [bbb_ego_allo.py](perception/bbb_ego_allo.py) · **Active vision test:** [bbb_step5_active_vision.py](experiments/bbb_step5_active_vision.py) · [Active vision chart](results/bbb-step5-active-vision.png)
- **WorldState v2 report:** [docs/worldstate-v2-report.md](docs/worldstate-v2-report.md) · **Code:** [world_state_v2.py](perception/world_state_v2.py) · [Local benchmark](experiments/test_world_state_v2.py) · [Colab Qwen3-4B Notebook](notebooks/embodied_diagnostic_qwen3_v2.ipynb) · [Results chart](results/embodied-diagnostic-v2-chart.png)
- **3D & 6-DoF Predictive Coding:** [docs/predictive-coding.md](docs/predictive-coding.md) · [MuJoCo `PC-3D`](experiments/predictive_coding_stage1.py) · [Real-world `BOP19 LM-O` `PC-6D`](experiments/bop_lmo_benchmark.py) · [`BOP19 LM-O` visual](results/bop-lmo-sota-diagnostic.png)

---

## v1 Module: Perception

Rather than reading only the final compressed layer of a vision model, this perception system extracts **multi-scale visual signals in parallel**, gates early spatial features with **top-down semantic feedback**, sharpens patch grids back to **pixel resolution with Joint Bilateral Upsampling (JBU)**, and grounds objects in **calibrated 3D stereo**.

```mermaid
flowchart LR
    RGB["Calibrated Stereo RGB<br/>(MuJoCo 224×224, B = 0.12 m)"] --> B["Frozen ViT Backbone<br/>(DINOv2-S/L or SigLIP So400m)"]
    B --> E["Early Block<br/>(edges & locality)"]
    B --> M["Mid Block<br/>(parts & shape)"]
    B --> L["Late Block<br/>(lighting/viewpoint-invariant semantics)"]
    L -->|"Top-down FG/BG gate"| F["Parallel Multi-Layer Readout<br/>(early + mid + late)"]
    E --> F
    M --> F
    L --> F
    F --> JBU["RGB-Guided JBU<br/>(16×16 → 224×224 pixel-sharp)"]
    F --> D["Monocular Metric Depth<br/>(ridge probe)"]
    F --> ST["Zero-Shot Stereo 3D<br/>(epipolar cosine matching)"]
```

- **Zero extra backbone forward passes:** `[early, mid, late]` patch tokens are read from a single frozen forward pass.
- **Why parallel + top-down gate:** Early layers preserve sharp spatial detail but leak lighting changes into background false positives under out-of-distribution (OOD) shift. Gating the parallel representation with the invariant late layer keeps both spatial sharpness and OOD robustness.
- **Why JBU:** ViT patch grids (`16×16` at `224×224`, patch size `14`) blur object boundaries. Joint Bilateral Upsampling snaps predictions back to exact RGB edges without retraining the backbone.

---

## Headline Results

### 1. Parallel + Top-Down Gate vs. Last-Layer-Only (`P02-vs-Pi`, Colab T4 GPU)

Benchmark across identical textured MuJoCo 3D stereo splits (`train=60`, `val_id=30`, `test_ood=30` with unseen warm side lighting, darker table, and steeper camera angle; `5` probe seeds; frozen backbones).

![OOD Benchmark Charts](results/p02-ours-vs-siglip-charts.png)

| Split | Variant | Patch mIoU (%) | Object Cls (%) | Mono Depth (cm) | Zero-Shot Stereo 3D (cm) | Stereo ≤ 10 cm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `test_ood` | `classical_rgb` (15-dim) | 76.0 ± 0.9 | 89.0 ± 0.5 | 6.75 | 7.73 ± 0.41 | 65.3% |
| `test_ood` | `siglip_so400m_last` (`π0`/`π0.5` encoder readout) | 66.7 ± 0.8 | 91.1 ± 0.2 | 3.40 | 8.36 ± 0.16 | 63.7% |
| `test_ood` | **`siglip_so400m_parallel_gated`** | **76.4 ± 0.4** | **92.6 ± 0.2** | **2.85** | **6.95 ± 0.15** | 71.0% |
| `test_ood` | `dinov2_large_last` | 59.2 ± 1.0 | 89.8 ± 0.2 | 3.30 | 7.38 ± 0.76 | 67.7% |
| `test_ood` | **`dinov2_large_parallel_gated`** | 68.0 ± 0.8 | 89.6 ± 0.2 | 3.28 | 7.23 ± 0.37 | **71.8%** |

**In-distribution (`val_id`) — `last` → `parallel_gated`:**
- **SigLIP So400m:** mIoU `65.1% → 78.2%` (`+13.1 pp`), Mono Depth `2.55 → 1.84 cm`, Stereo 3D `9.47 → 7.49 cm`, Stereo ≤ 10 cm `54.0% → 66.8%`.
- **DINOv2-L:** mIoU `71.1% → 76.8%` (`+5.7 pp`), Mono Depth `2.68 → 1.90 cm`, Stereo 3D `7.73 → 7.48 cm`.

### 2. Exact `224×224` Pixel-Sharp Upsampling (Nearest → JBU, `test_ood`)

![OOD Pixel-Sharp Masks](results/p02-ours-vs-siglip-masks.png)

| Backbone (Parallel + Gate) | Pixel mIoU | Boundary F1 (2 px) | Det F1@0.50 |
| --- | ---: | ---: | ---: |
| `siglip_so400m` | `53.8%` → **`86.1%`** (`+32.3 pp`) | `46.1%` → **`92.3%`** (`+46.2 pp`) | `68.3%` → **`99.2%`** |
| `dinov2_large` | `50.2%` → **`85.6%`** (`+35.4 pp`) | `44.4%` → **`90.9%`** (`+46.5 pp`) | `55.8%` → **`100.0%`** |

### 3. Hardware Footprint (Colab T4 GPU)

| Backbone | Params | Latency (`ms/img`) | Peak VRAM (`MB`) |
| --- | ---: | ---: | ---: |
| `dinov2_large` (`reg4`, blocks `[7, 15, 23]`) | 303.23 M | 53.81 | 1,262.4 |
| `siglip_so400m` (`patch14_224`, blocks `[8, 17, 26]`) | 427.68 M | 60.57 | 1,784.3 |

### 4. Supporting First-Principles Experiments (`P00`–`P02a` & `P02-Real`)

| Stage | Module | Key Finding |
| --- | --- | --- |
| `P00` | `perception/stereo.py` | Visible color-centroid triangulation fails under occlusion (`3.83 cm` → `43.14 cm` median 3D error) because each eye sees a different visible patch. |
| `P01a/b` | `perception/hierarchy.py`, `perception/module1_p01b.py` | Parallel raw-RGB specialists + distributed oriented seams reach `100.0%` ID accuracy on same-color occlusion vs. `45–55%` for serial cascades. |
| `P02a` | `perception/stereo_stream.py` | Edge-aware SGM + Left-Right Consistency cuts dense pixel `bad>2px` from `70.1%` → `0.1%` and cuts same-color far 3D error 6× (`46.17` → `7.64 cm`). |
| `P02-Real` | `experiments/ch02_real_backbone.py` | Frozen `DINOv2-S/14` (`21.63M`, `~9 ms/img` on Apple M2 MPS): naive parallel `[3, 7, 11]` drops to `41.0%` OOD mIoU; top-down B11 gating recovers it to `68.2%` (`+27.2 pp`) and `74.0%` OOD stereo ≤ 10 cm. |

Full write-up with ablations and failure analyses: [docs/perception-report.md](docs/perception-report.md).

---

## v1.1 Module: 3D & 6-DoF Predictive Coding (Frozen ViTs)

Instead of guessing an object's pose in one forward pass, **Predictive Coding** stores a small 3D memory of frozen ViT features built from canonical views and **iteratively refines pose** until the predicted visible features match what the camera sees (using a Huber cap so occluded pixels are ignored instead of corrupting the estimate).

### A. Finding 0-Pixel Hidden Grasp Points (`PC-3D`, MuJoCo)

Compares `PC-3D` (**8 stereo views/obj**, zero training ground-truth depth/masks) against a strong feedforward MLP (`FF256`, **64 views/obj** = 8× more training data) across `DINOv3-L` and `SigLIP2 So400m`.

![PC-3D Hidden Grasp Points](results/pc3d-stage1-selfcal-hero.png)
![PC-3D Benchmark Charts](results/pc3d-stage1-selfcal-benchmarks.png)

| Backbone & split | Cls acc (`FF256` → **`PC-3D`**) | Center XY (`FF256` → **`PC-3D`**) | Yaw (`FF256` → **`PC-3D`**) | Hidden 3D (`FF256` → **`PC-3D`**) | Within 3 cm (`FF256` → **`PC-3D`**) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SigLIP2`, `unseen_rot_pos` | 100.0% → 100.0% | 4.23 → **1.48 cm** | **7.0°** → 10.4° | 2.13 → **1.83 cm** | 75.0% → **85.0%** |
| `SigLIP2`, `heavy_occlusion` | 56.7% → **70.0%** | 11.93 → **5.82 cm** | **55.5°** → 61.9° | **6.80** → 7.46 cm | 7.5% → **22.5%** |
| `SigLIP2`, `ood_pitch_light_occ` | 60.8% → **77.5%** | 9.68 → **3.11 cm** | 53.0° → **21.8°** | 6.53 → **3.95 cm** | 5.8% → **35.0%** |
| `DINOv3-L`, `unseen_rot_pos` | 100.0% → 100.0% | 3.56 → **1.13 cm** | **6.3°** → 11.4° | 2.26 → **1.99 cm** | 66.7% → **80.0%** |
| `DINOv3-L`, `heavy_occlusion` | 45.0% → **50.0%** | 15.03 → **7.39 cm** | 80.3° → **62.5°** | 6.88 → **5.88 cm** | 6.7% → **27.5%** |
| `DINOv3-L`, `ood_pitch_light_occ` | **54.2%** → 52.5% | 13.71 → **6.91 cm** | 77.2° → **53.0°** | 7.27 → **6.76 cm** | 7.5% → **32.5%** |

*Trade-off:* `PC-3D` takes `65–81 ms/obj` vs. `2.4–3.8 ms/obj` for `FF256`, and `FF256` still wins clean-view yaw (`6.3–7.0°` vs. `10.4–11.4°`). Raw data: [results/pc3d-stage1-selfcal-results.json](results/pc3d-stage1-selfcal-results.json).

### B. Real-World 6-DoF Test (`BOP19 LM-O`, 711 Occluded Kinect Instances)

Zero pose-estimation training, using frozen `DINOv2-S/14` (`21.6M`) + 8-roll aligned crops + bidirectional occlusion-aware depth checks, built strictly from the 8 CAD `.ply` meshes.

![BOP19 LM-O Diagnostic](results/bop-lmo-sota-diagnostic.png)

| Variant | `ADD(-S) 0.1d` | `AR (MSSD+MSPD)` | `10° / 5 cm` | Med Rot (°) | Med Trans (cm) | Speed (ms/obj) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `template_2d_retrieval` | 0.0% | 5.0% | 0.1% | 140.6° | 2.83 cm | **0.9 ms** |
| `coarse_3d_sweep_rgb` (k=0) | 0.1% | 6.1% | 0.1% | 132.0° | 2.83 cm | 99.9 ms |
| `predictive_coding_6d_rgb` | 1.1% | 17.5% | 3.4% | 103.0° | 2.53 cm | 344.4 ms |
| **`predictive_coding_6d_rgbd`** | **53.9%** | **53.1%** | **39.8%** | **14.1°** | **0.89 cm** | 403.9 ms |

Per-object `AR (MSSD+MSPD)`: `glue` `75.0%`, `can` `72.9%`, `driller` `69.8%`, `ape` `62.0%`, `duck` `42.6%`, `cat` `40.3%`, `eggbox` `35.0%`, `holepuncher` `30.8%`. Raw data: [results/bop-lmo-sota-results.json](results/bop-lmo-sota-results.json).

*Fairness note:* Published SOTA (`FoundationPose: 78.8%` full AR) includes `VSD` and an external 2D detector (`CNOS`), whereas this zero-training run reports `MSSD+MSPD` AR using oracle 2D `mask_visib` on 100 uniformly sampled BOP19 frames. The main remaining failure mode is 180° flips on uniform-color / near-symmetric shapes (`holepuncher`, `eggbox`, `cat`, `duck`).

---

## Honest Scope & Limitations

- **Perception-only vs. full VLA:** The `SigLIP So400m` comparison evaluates the open vision-encoder readout (`last` layer vs. `parallel_gated`), **not** full fine-tuned `π0`/`π0.5`/`π1` VLA policies (`π1` weights are closed-source). Better perception metrics do not automatically guarantee better downstream robot task success.
- **Probe capacity:** `*_parallel_gated` variants use a `3×` wider linear probe input (`3C` concatenated multi-layer features vs. `C` for `*_last`) plus the extra binary foreground/background gate head. The `dinov2_last_b11_gated` control in [docs/perception-report.md](docs/perception-report.md) isolates the gate-only effect from the multi-layer gain.
- **Simulation scope:** Experiments use 4 primitive MuJoCo shapes with clean color contrast against the tabletop (favorable for RGB-guided JBU). Minor edge spillover is visible on the red cube's reflection and the dark blue cylinder's shadow edge in the masks image above.
- **Seed coverage:** Patch-level tables report 5-seed means ± std; the `224×224` pixel JBU table ran on seed 0.
- **Coarse patch stereo:** Zero-shot `16×16` patch stereo plateaus around `~6–7 cm` vs. `~1.5 cm` for pixel-level stereo (`P02a`).

---

## Reproduce

```sh
git clone https://github.com/vizn01/generalised.git
cd generalised
```

### 1. Classical stereo baselines (no GPU required)
```sh
# P00 (Python 3.10+ standard library only)
python3 -m perception.stereo --seed 7 --scenes 120 --baseline-m 0.12 | diff -u results/stereo-baseline.json -

# Install dependencies for NumPy / PyTorch / MuJoCo experiments
pip install -r requirements.txt

# P01a, P01b, P02a
python3 -m perception.hierarchy --seed 7 --scenes 120 --baseline-m 0.12
python3 -m perception.module1_p01b --seed 7 --scenes 120 --baseline-m 0.12
python3 -m perception.stereo_stream --seed 7 --scenes 120 --baseline-m 0.12
```

### 2. Frozen DINOv2-S/14 & JBU in MuJoCo 3D (local GPU / Apple MPS / CPU)
```sh
python3 -m experiments.ch02_real_backbone --train-scenes 60 --eval-scenes 30 --seeds 5 \
  --save-figure results/ch02-backbone-diagnostic.png

python3 -m experiments.ch02_pixel_sharp --train-scenes 60 --eval-scenes 30
```

### 3. `SigLIP So400m` vs. `DINOv2-L` + JBU (free Google Colab T4 GPU)
Open [notebooks/p02_ours_vs_siglip_pi.ipynb](notebooks/p02_ours_vs_siglip_pi.ipynb) in Google Colab, select **T4 GPU**, and run all cells. No API keys or private credentials are required.

### 4. 3D & 6-DoF Predictive Coding
```sh
# MuJoCo Stage-1 (or open notebooks/predictive_coding_stage1_colab.ipynb on Colab T4)
python3 -m experiments.predictive_coding_stage1 --backbone vit_so400m_patch14_siglip_224.v2_webli

# Real-world BOP19 LM-O (after downloading bop-benchmark/lmo from Hugging Face)
python3 -m experiments.bop_lmo_benchmark --data-dir /path/to/bop_lmo --max-frames 100 \
  --save-figure results/bop-lmo-sota-diagnostic.png
```

### 5. WorldState v2 (Kahneman Object Files — 8-Axis Independent Diagnostic)
```sh
# Local deterministic v1 vs v2 check (DINOv2-S/14, ~36s on Apple M2 MPS -> 96.9% / 31 of 32)
python3 -m experiments.test_world_state_v2 --train-scenes 48
```
For the end-to-end `SigLIP2 So400m` + `Qwen/Qwen3-4B` benchmark (`46.9%` → **`87.5%`**, matching Oracle GT), open [notebooks/embodied_diagnostic_qwen3_v2.ipynb](notebooks/embodied_diagnostic_qwen3_v2.ipynb) in Google Colab (`T4 GPU`).

![WorldState v1 vs v2 vs Oracle](results/embodied-diagnostic-v2-chart.png)

---

## Repository Layout

```text
generalised/
├── README.md
├── LICENSE                 # Apache-2.0
├── requirements.txt
├── docs/
│   ├── perception-report.md
│   ├── predictive-coding.md
│   └── worldstate-v2-report.md
├── perception/             # Classical stereo + Object-File WorldState v2
│   ├── stereo.py
│   ├── hierarchy.py
│   ├── module1_p01b.py
│   ├── stereo_stream.py
│   ├── world_state.py
│   ├── module3_p03b.py
│   ├── ego_allo.py
│   └── world_state_v2.py
├── experiments/            # MuJoCo 3D frozen ViT, JBU, PC-3D/6D & 8-Axis Diagnostic
│   ├── ch02_real_backbone.py
│   ├── ch02_pixel_sharp.py
│   ├── predictive_coding_stage1.py
│   ├── bop_lmo_benchmark.py
│   ├── embodied_diagnostic.py
│   └── test_world_state_v2.py
├── notebooks/              # Reproducible Colab T4 notebooks
│   ├── p02_ours_vs_siglip_pi.ipynb
│   ├── predictive_coding_stage1_colab.ipynb
│   └── embodied_diagnostic_qwen3_v2.ipynb
└── results/                # Versioned JSON metrics & diagnostic PNGs
```

---

## License

Released under the [Apache-2.0 License](LICENSE).
