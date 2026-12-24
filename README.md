# Generalised

**Generalised** is an independent solo research project where I'm building and testing modular, neuroscience-inspired architectures for **general-purpose robots** — from perception and spatial understanding to memory, world modeling, attention, reasoning, and action. Each module is developed and benchmarked in controlled simulation before being released here.

> **Current release (v1.2 — Perception + Predictive Coding 3D/6D):** Covers the reproducible perception benchmarks (`P00`–`P02-vs-Pi`), the Stage-1 Predictive Coding 3D viewpoint benchmark (`DINOv2-S`, `DINOv3-L`, `SigLIP2 So400m`), and real-world 6-DoF validation on the official **BOP19 LM-O** Kinect RGB-D dataset (`53.1%` AR across `711` occluded instances, zero pose training). Additional modules (world modeling, attention, reasoning, and control) will be published as they reach verified milestones.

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

## v1.1 Experiment: Predictive Coding 3D Mental Rotation (Viewpoint Invariance)

Rather than forcing a single feedforward pass to be viewpoint-invariant, this experiment tests whether storing **compact 3D semantic object memory** (built strictly from **8 canonical stereo RGB views per object**, zero GT depth), performing **internal 3D spatial transformations**, and iteratively minimizing **self-calibrated Huber-capped visible prediction error** ($\tau^* = Q_{0.60}(e_{\text{in}})$) can recover 3-DoF `(x, y, yaw)` pose and infer **completely hidden (`0`-pixel) 3D grasp points** under unseen camera pitch, dimmed warm lighting, and ~45% occlusion.

- **Zero test-time GT center & zero GT depth:** Every model starts from the exact same noisy stereo RGB centroid.
- **Stronger feedforward baseline (`8×` more data):** `feedforward_strong_256` trains on `256` random `(x, y, yaw)` stereo views (3 seeds) vs. `32` canonical memory views for Predictive Coding 3D.

![0-Pixel Hidden Grasp Points](results/pc3d-stage1-selfcal-hero.png)

![Cross-Backbone Predictive Coding Benchmarks](results/pc3d-stage1-selfcal-benchmarks.png)

### Headline Results (`ood_pitch_light_occ`: unseen 33° pitch + dim warm light + ~45% occlusion)

| Backbone (Auto $\tau^*$) | Method | Class Acc | 3D Center (cm) | Yaw Err | Hidden Pt (cm) | Hidden ≤ 3 cm | Latency/Obj |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DINOv2-S/14`** (`τ*=0.27`) | `feedforward_strong_256` (`8×` data) | 71.4% | 5.47 | 46.2° | 6.89 | 8.3% | 0.4 ms |
| | `coarse_3d_sweep_only` (`k=0`) | 75.0% | 5.47 | 44.3° | 9.83 | 17.9% | 8.1 ms |
| | **`predictive_coding_3d`** (`32` views) | **92.9%** | **1.41** | **17.8°** | **2.92** | **53.6%** (**6.4×**) | 48.9 ms |
| **`DINOv3-L/16`** (`τ*=0.18`) | `feedforward_strong_256` (`8×` data) | **54.2%** | 13.71 | 77.2° | 7.27 | 7.5% | 3.1 ms |
| | `coarse_3d_sweep_only` (`k=0`) | 47.5% | 13.71 | 77.1° | 13.85 | 10.0% | 15.1 ms |
| | **`predictive_coding_3d`** (`32` views) | 52.5% | **6.91** | **53.0°** | **6.76** | **32.5%** (**4.3×**) | 66.4 ms |
| **`SigLIP2 So400m`** (`τ*=0.39`) | `feedforward_strong_256` (`8×` data) | 60.8% | 9.68 | 53.0° | 6.53 | 5.8% | 3.3 ms |
| | `coarse_3d_sweep_only` (`k=0`) | 55.0% | 9.68 | 70.2° | 10.07 | 10.0% | 11.4 ms |
| | **`predictive_coding_3d`** (`32` views) | **77.5%** | **3.11** | **21.8°** | **3.95** | **35.0%** (**6.0×**) | 72.3 ms |

- **Clean unseen pose (`unseen_rot_pos`, hidden ≤ 3 cm):** `predictive_coding_3d` (32 views) also beat `feedforward_strong_256` (256 views) across all three backbones: **89.3%** vs 67.9% (`DINOv2-S`), **80.0%** vs 66.7% (`DINOv3-L`), and **85.0%** vs 75.0% (`SigLIP2 So400m`).
- **Self-calibration ablation:** Replacing a fixed $\tau = 0.28$ with self-calibrated $\tau^*$ cut `SigLIP2` OOD hidden-point error in half (`8.74 → 3.95 cm`) and lifted clean unseen `≤ 3 cm` from `52.5% → 85.0%`; GPU-batching cut per-object runtime `14.6×–25.5×` (`~66–72 ms/obj`).

### Real-World 6-DoF Validation: Official BOP19 LM-O Kinect RGB-D (`711` Occluded Instances, Zero Training)

Upgrading from 3-DoF tabletop yaw to full **6-DoF $SE(3)$** with 8-roll alignment, closed-form front-surface translation alignment ($t_{\text{aligned}}(R) = c_{\text{obs}} - c_{\text{front}}(R)$), and bidirectional occlusion-aware depth error reaches **`53.1%` BOP AR** (`53.9%` `ADD(-S) 0.1d`, **`0.89 cm`** median 3D translation, **`14.1°`** median rotation) on **711 real occluded Microsoft Kinect instances** (100 uniform frames, all 8 household objects, frozen `21.6M` `DINOv2-S/14`, **zero pose training**):

![Real-World BOP19 LM-O Results](results/bop-lmo-sota-diagnostic.png)

| Variant (`DINOv2-S/14` frozen) | `ADD(-S) 0.1d` | `AR (MSSD+MSPD)` | `10° / 5 cm` | Med Rot | Med Trans |
| --- | ---: | ---: | ---: | ---: | ---: |
| `template_2d_retrieval` | 0.0% | **5.0%** | 0.1% | 140.6° | 2.83 cm |
| `coarse_3d_sweep_rgb` (`k = 0`) | 0.1% | **6.1%** | 0.1% | 132.0° | 2.83 cm |
| `predictive_coding_6d_rgb` | 1.1% | **17.5%** | 3.4% | 103.0° | 2.53 cm |
| **`predictive_coding_6d_rgbd`** | **53.9%** | **53.1%** (**10.7×**) | **39.8%** | **14.1°** | **0.89 cm** |

*(Scope note: my runs use oracle 2D `mask_visib` and report `MSSD+MSPD` AR without `VSD`, whereas published trained SOTA anchors like FoundationPose `78.8%` use CNOS 2D detections and full `VSD+MSSD+MSPD` AR.)*

Full report, ablations, per-object table, and limitations: [docs/predictive-coding-report.md](docs/predictive-coding-report.md).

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

### 4. Predictive Coding 3D & Real-World BOP19 LM-O 6-DoF
```sh
# Local 3-DoF Stage-1 (DINOv2-S/14, zero GT center & zero GT depth)
python3 -m experiments.predictive_coding_stage1 --test-per-split 28 --ff-train-per-obj 64 \
  --save-hero results/pc3d-stage1-m2-hero.png

# Real-world 6-DoF BOP19 LM-O (after downloading bop-benchmark/lmo)
python3 -m experiments.bop_lmo_benchmark --data-dir /path/to/bop_lmo --max-frames 100 \
  --save-figure results/bop-lmo-sota-diagnostic.png
```
For `DINOv3-L` + `SigLIP2 So400m` on a free T4 GPU, open [notebooks/predictive_coding_stage1_colab.ipynb](notebooks/predictive_coding_stage1_colab.ipynb) in Google Colab and run all cells.

---

## Repository Layout

```text
generalised/
├── README.md
├── LICENSE                 # Apache-2.0
├── requirements.txt
├── docs/
│   ├── perception-report.md
│   └── predictive-coding-report.md
├── perception/             # Classical baselines (P00–P02a)
│   ├── stereo.py
│   ├── hierarchy.py
│   ├── module1_p01b.py
│   └── stereo_stream.py
├── experiments/            # MuJoCo 3D frozen ViT, JBU, PC-3D & BOP19 LM-O 6-DoF
│   ├── ch02_real_backbone.py
│   ├── ch02_pixel_sharp.py
│   ├── predictive_coding_stage1.py
│   └── bop_lmo_benchmark.py
├── notebooks/              # Reproducible Colab T4 benchmarks
│   ├── p02_ours_vs_siglip_pi.ipynb
│   └── predictive_coding_stage1_colab.ipynb
└── results/                # Versioned JSON metrics & diagnostic PNGs
```

---

## License

Released under the [Apache-2.0 License](LICENSE).
