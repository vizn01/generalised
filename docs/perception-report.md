# Chapter 2 Technical Report: Perceiving

**Project:** Generalised Robotics  
**Neuroscience anchor:** Richard Passingham, *Cognitive Neuroscience: A Very Short Introduction*, Chapter 2 (*Perceiving*)  
**Core question:** How should a robot extract **both** invariant semantic identity (*what*) and metric 3D spatial geometry (*where*) from calibrated stereo RGB without losing precision under occlusion, repeated appearances, or unseen lighting and viewpoints?

---

## 1. Executive Summary

Across four controlled simulation studies—progressing from a dependency-free stereo smoke test (`P00`), to parallel specialist binding (`P01a/b`), to dense stereo cost-volume fusion (`P02a`), and finally to a **frozen 21.63M-parameter DINOv2 ViT-S/14 with registers running at `8.93 ms/img` on Apple M2 MPS in MuJoCo 3D physics (`P02-Real`)**—we found four reproducible design rules:

1. **Serial compression compounds error along two independent axes (`P01a/b`).** Early spatial downsampling degrades occluded far-object 3D error from `1.55 cm` (`stride 1`) → `4.73 cm` (`stride 2`) → `9.75 cm` (`stride 4`). Early semantic quantization permanently erases intra-object cues (`45.0%` ID, `0.0%` ≤5 cm on identical base colors vs. `100.0%` ID for parallel raw-RGB specialists).
2. **Dense stereo geometry resolves what single-view semantics cannot (`P02a`).** Edge-aware SGM cost filtering + Left-Right Consistency (LRC) cuts pixel `bad>2px` error from `70.1% → 0.1%` (`separated_clean`) and reduces same-color occluded far-object 3D error **6×** (`46.17 cm → 7.64 cm`).
3. **Naive parallel multi-layer ViT fusion overfits to OOD lighting (`P02-Real`).** Concatenating frozen DINOv2 Blocks `[3, 7, 11]` achieves the best in-distribution segmentation (`85.4%` mIoU vs. `70.6%` last-layer-only), **but collapses to `41.0%` mIoU under unseen dimmed warm lighting and a steeper 33° camera angle** because early Block 3 leaks low-level table lighting into background false positives.
4. **Top-down late-layer gating recovers OOD robustness while keeping parallel spatial sharpness (`P02-Real`).** Using OOD-invariant late Block 11 as a top-down foreground gate over parallel `[3, 7, 11]` lifts OOD mIoU by **`+27.2 pp` (`41.0% → 68.2%`)**, cuts OOD zero-shot stereo 3D error in half (`13.04 cm → 6.71 cm`), and achieves the **highest OOD zero-shot stereo ≤10 cm accuracy of all 6 variants (`74.0%`, vs. `57.8%` last-layer-only, `61.8%` last-layer-gated, and `62.8%` classical RGB)**.

---

## 2. Architecture Tested

```mermaid
flowchart LR
    RGB["Calibrated Stereo RGB<br/>(MuJoCo 224x224, B=0.12m)"] --> B["Frozen DINOv2 ViT-S/14<br/>(21.63M params, 4 registers, MPS 8.93ms)"]
    B --> E["Early Block 3<br/>(sharp edges & locality)"]
    B --> M["Mid Block 7<br/>(parts & shape)"]
    B --> L["Late Block 11<br/>(viewpoint/lighting-invariant semantics)"]
    L -->|"Top-down FG/BG gate<br/>(Passingham Ch. 2 feedback)"| F["Unified Parallel Readout<br/>(B3 + B7 + B11)"]
    E --> F
    M --> F
    L --> F
    F --> S["Semantic Segmentation<br/>(4 3D object classes)"]
    F --> D["Monocular Metric Depth<br/>(ridge probe)"]
    F --> ST["Zero-Shot Cross-View Stereo<br/>(epipolar cosine matching -> 3D)"]
```

---

## 3. Main Experiment (`P02-Real`): Frozen DINOv2 in Textured MuJoCo 3D

**Reproduce:**
```sh
python3 -m experiments.ch02_real_backbone --train-scenes 60 --eval-scenes 30 --seeds 5 \
  --save-figure results/ch02-backbone-diagnostic.png > results/ch02-backbone-results.json
```

- **Environment:** MuJoCo `4.2.0` tabletop with 4 textured 3D classes (`box`, `cylinder`, `sphere`, `capsule`), shadows, random yaw rotations, and occlusions.
- **Splits:** `train` (`60` pairs, studio light, 20° elevation), `val_id` (`30` pairs, same light/camera, unseen layouts), `test_ood` (`30` pairs, **unseen dimmed warm side light + darker table + steeper 33° camera angle + tighter clustering**).
- **Zero test-time leakage:** Backbone weights are 100% frozen. Linear/ridge probes are fit strictly on `train` (standardized with `train` mean/std only). Zero-shot stereo matching uses **no stereo training at all**—only epipolar cosine similarity on frozen patch tokens.
- **Hardware:** Apple M2 (16 GB unified memory), PyTorch `2.16.0` on MPS (`8.93 ms/img` for DINOv2; `2.91 ms/img` for classical RGB patches).

### 3.1 In-Distribution Results (`val_id`, 5 probe seeds, mean ± std)

| Variant | Dim | FG mIoU (%) | Object Cls (%) | Mono Depth Med (cm) | Zero-Shot Stereo 3D (cm) | Stereo ≤ 10 cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `classical_rgb` | 15 | 70.1 ± 1.4 | 96.3 ± 0.3 | 7.41 ± 0.00 | 8.50 ± 0.30 | 62.0% |
| `dinov2_early_b3` | 384 | 83.6 ± 0.5 | 97.3 ± 0.1 | 2.69 ± 0.00 | 6.51 ± 0.08 | 64.8% |
| `dinov2_last_b11` | 384 | 70.6 ± 0.3 | 94.2 ± 0.3 | 3.36 ± 0.00 | 7.33 ± 0.26 | 65.0% |
| `dinov2_last_b11_gated` | 384 | 73.3 ± 0.1 | 91.9 ± 0.2 | 3.36 ± 0.00 | 7.58 ± 0.07 | 61.2% |
| `dinov2_parallel_naive` | 1152 | **85.4 ± 0.5** | **97.8 ± 0.2** | **2.00 ± 0.00** | **5.75 ± 0.05** | **76.3%** |
| `dinov2_parallel_topdown_gated` | 1152 | 80.1 ± 0.1 | 94.2 ± 0.2 | **2.00 ± 0.00** | 5.92 ± 0.15 | 76.2% |

### 3.2 Out-of-Distribution Results (`test_ood`: unseen lighting + unseen 33° camera angle)

| Variant | Dim | FG mIoU (%) | Object Cls (%) | Mono Depth Med (cm) | Zero-Shot Stereo 3D (cm) | Stereo ≤ 10 cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `classical_rgb` | 15 | **76.8 ± 0.7** | 89.5 ± 0.6 | 6.73 ± 0.00 | 7.67 ± 0.35 | 62.8% |
| `dinov2_early_b3` | 384 | 33.4 ± 1.1 | 96.3 ± 0.2 | 4.65 ± 0.00 | 15.66 ± 0.36 | 17.5% |
| `dinov2_last_b11` | 384 | 52.5 ± 2.2 | 91.9 ± 0.2 | 4.61 ± 0.00 | 8.83 ± 0.20 | 57.8% |
| `dinov2_last_b11_gated` | 384 | 60.7 ± 2.1 | 91.3 ± 0.2 | 4.61 ± 0.00 | 8.23 ± 0.44 | 61.8% |
| `dinov2_parallel_naive` | 1152 | 41.0 ± 0.2 | **96.5 ± 0.4** | **3.26 ± 0.00** | 13.04 ± 0.43 | 31.8% |
| **`dinov2_parallel_topdown_gated`** | 1152 | **68.2 ± 1.2** | **95.3 ± 0.5** | **3.26 ± 0.00** | **6.71 ± 0.45** | **74.0%** |

- **Gate vs. parallel multi-layer attribution (`test_ood`):** Adding the B11 binary FG/BG gate alone (`dinov2_last_b11` → `dinov2_last_b11_gated`) accounts for `+8.2 pp` mIoU (`52.5% → 60.7%`) and a modest stereo gain (`8.83 → 8.23 cm`, `+4.0 pp` stereo `≤10 cm`), while leaving monocular depth unchanged (`4.61 cm`) and slightly reducing object classification (`91.9% → 91.3%`). Adding parallel `[B3, B7, B11]` features on top of that gate (`dinov2_last_b11_gated` → `dinov2_parallel_topdown_gated`) delivers an additional **`+7.5 pp` mIoU** (`60.7% → 68.2%`), **`+4.0 pp` object classification** (`91.3% → 95.3%`), **all of the monocular depth reduction** (`4.61 → 3.26 cm`, `-1.35 cm`), and **most of the stereo 3D gain** (`8.23 → 6.71 cm`, `-1.52 cm`; `+12.2 pp` stereo `≤10 cm`, `61.8% → 74.0%`).

Visual comparison: [ch02-backbone-diagnostic.png](../results/ch02-backbone-diagnostic.png) · Raw JSON: [ch02-backbone-results.json](../results/ch02-backbone-results.json)

---

## 4. Supporting First-Principles Experiments (`P00`–`P02a`)

| Stage | Script | Key Controlled Finding |
| --- | --- | --- |
| `P00` | [perception/stereo.py](../perception/stereo.py) | Visible color-centroid triangulation degrades from `3.83 cm` → `43.14 cm` under occlusion because each view sees a different visible fraction. |
| `P01a/b` | [perception/hierarchy.py](../perception/hierarchy.py), [perception/module1_p01b.py](../perception/module1_p01b.py) | Parallel raw-RGB specialists + distributed oriented seams reach `100.0%` ID on same-color occlusion vs. `45–55%` for serial cascades; ablating border ownership drops accuracy by `-18.4 pp`. |
| `P02a` | [perception/stereo_stream.py](../perception/stereo_stream.py) | Edge-aware SGM + LRC cuts dense pixel `bad>2px` from `70.1% → 0.1%` and cuts same-color far 3D error `6×` (`46.17 → 7.64 cm`). |

---

## 5. Honest Failure Analysis & Limitations

1. **Classical RGB still held higher raw OOD mIoU (`76.8%` vs. `68.2%`)** because the 4 MuJoCo objects kept distinct base hues against a neutral table; however, `dinov2_parallel_topdown_gated` beat `classical_rgb` on object classification (`95.3%` vs. `89.5%`), monocular metric depth (`3.26 cm` vs. `6.73 cm`, **2× better**), and zero-shot stereo 3D localization (`6.71 cm / 74.0%` vs. `7.67 cm / 62.8%`).
2. **Coarse `16×16` ViT patch grid limits sub-centimeter stereo precision:** at `224×224` with patch size `14`, one patch spans `14 px`, so zero-shot patch stereo plateaus around `~5.9–6.7 cm` vs. `~1.5 cm` for pixel-level stereo (`P02a`). Combining DINOv2's semantic/monocular features with a high-resolution stereo head (like FoundationStereo's Side-Tuning Adapter) is the clear next step when scaling to heavy cloud GPUs.
3. **Bug caught during experimentation:** MuJoCo's infinite background sky (`107 m`) initially contaminated border-patch median depths (`455–748 cm` error); restricting foreground patch depth targets to object pixels fixed this (`2.00 cm` ID / `3.26 cm` OOD).
4. **OOD dataset scope:** `test_ood` shifts lighting, shadows, table darkness, and camera elevation, but still uses the same 4 primitive MuJoCo shapes. Testing on real-world YCB/household meshes and unseen textures is the next scaling step (suited for a cloud GPU notebook).

---

## 6. Scaling Benchmark (`P02-vs-Pi`, Colab T4 GPU): `SigLIP So400m` (`π0`/`π0.5` Encoder) vs. `DINOv2-L` + Ours

To verify whether our parallel multi-layer + top-down gate + JBU architecture generalizes beyond `DINOv2-S/14`—and to benchmark directly against the open vision encoder family used in Physical Intelligence's `π0`/`π0.5` (`SigLIP So400m`; note `π1` weights are closed-source)—we ran [notebooks/p02_ours_vs_siglip_pi.ipynb](../notebooks/p02_ours_vs_siglip_pi.ipynb) on a **Google Colab T4 GPU** across identical MuJoCo 3D splits (`train=60`, `val_id=30`, `test_ood=30`, `5` probe seeds).

Raw JSON: [p02-ours-vs-siglip-results.json](../results/p02-ours-vs-siglip-results.json) · Charts: [p02-ours-vs-siglip-charts.png](../results/p02-ours-vs-siglip-charts.png) · Masks: [p02-ours-vs-siglip-masks.png](../results/p02-ours-vs-siglip-masks.png)

### 6.1 Hardware Footprint (Colab T4 GPU)

| Backbone | Params | Latency (`ms/img`) | Peak VRAM (`MB`) |
| --- | ---: | ---: | ---: |
| `classical_rgb` | 0.0 M | 21.36 (CPU) | 0.0 |
| `dinov2_large` (`reg4`, blocks `[7,15,23]`) | 303.23 M | **53.81** | **1,262.4** |
| `siglip_so400m` (`patch14_224`, blocks `[8,17,26]`) | 427.68 M | 60.57 | 1,784.3 |

### 6.2 Patch-Level Results (`5`-seed mean ± std)

| Split | Variant | mIoU (%) | Object Cls (%) | Mono Depth (cm) | Zero-Shot Stereo 3D (cm) | Stereo ≤ 10 cm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `val_id` | `classical_rgb` | 70.2 ± 1.3 | **96.4 ± 0.2** | 7.50 | 8.37 ± 0.31 | 63.0% |
| `val_id` | `siglip_so400m_last` (`π0`/`π0.5` readout) | 65.1 ± 0.2 | 96.3 ± 0.2 | 2.55 | 9.47 ± 0.10 | 54.0% |
| `val_id` | **`siglip_so400m_parallel_gated` (Ours)** | **78.2 ± 0.3** | 95.5 ± 0.2 | **1.84** | **7.49 ± 0.06** | **66.8%** |
| `val_id` | `dinov2_large_last` | 71.1 ± 0.4 | 93.1 ± 0.3 | 2.68 | 7.73 ± 0.11 | 63.3% |
| `val_id` | **`dinov2_large_parallel_gated` (Ours)** | 76.8 ± 0.6 | 91.7 ± 0.6 | 1.90 | **7.48 ± 0.17** | 62.5% |
| `test_ood` | `classical_rgb` | 76.0 ± 0.9 | 89.0 ± 0.5 | 6.75 | 7.73 ± 0.41 | 65.3% |
| `test_ood` | `siglip_so400m_last` (`π0`/`π0.5` readout) | 66.7 ± 0.8 | 91.1 ± 0.2 | 3.40 | 8.36 ± 0.16 | 63.7% |
| `test_ood` | **`siglip_so400m_parallel_gated` (Ours)** | **76.4 ± 0.4** | **92.6 ± 0.2** | **2.85** | **6.95 ± 0.15** | 71.0% |
| `test_ood` | `dinov2_large_last` | 59.2 ± 1.0 | 89.8 ± 0.2 | 3.30 | 7.38 ± 0.76 | 67.7% |
| `test_ood` | **`dinov2_large_parallel_gated` (Ours)** | 68.0 ± 0.8 | 89.6 ± 0.2 | 3.28 | 7.23 ± 0.37 | **71.8%** |

### 6.3 Exact `224×224` Pixel-Sharp Upsampling (FeatUp-style JBU vs. Nearest)

| Split | Backbone (Parallel + Gate) | Pixel mIoU (Nearest → **JBU**) | Boundary F1 2px (Nearest → **JBU**) | Det F1@0.50 (Nearest → **JBU**) |
| --- | --- | ---: | ---: | ---: |
| `val_id` | `siglip_so400m` | 54.4% → **84.5%** | 43.4% → **88.6%** | 64.2% → **99.2%** |
| `val_id` | `dinov2_large` | 55.3% → **85.8%** | 45.5% → **90.1%** | 67.5% → **99.2%** |
| `test_ood` | `siglip_so400m` | 53.8% → **86.1%** (`+32.3 pp`) | 46.1% → **92.3%** (`+46.2 pp`) | 68.3% → **99.2%** |
| `test_ood` | `dinov2_large` | 50.2% → **85.6%** (`+35.4 pp`) | 44.4% → **90.9%** (`+46.5 pp`) | 55.8% → **100.0%** |

**Key takeaway:** Our parallel multi-layer + top-down late-layer gate architecture is **backbone-agnostic**—with zero extra forward passes, it improved **both** `SigLIP So400m` (`+13.1 pp` ID / `+9.7 pp` OOD mIoU, `-28%` / `-16%` mono depth error, `+12.8 pp` / `+7.3 pp` stereo `≤10 cm`) and `DINOv2-L` (`+5.7 pp` ID / `+8.8 pp` OOD mIoU, `+4.1 pp` OOD stereo `≤10 cm`), and **JBU pushed OOD object detection F1@0.50 to `99.2%` (`SigLIP`) and `100.0%` (`DINOv2-L`)**.

### 6.4 Fairness & Scope Note

- **Probe capacity:** `*_parallel_gated` variants use a `3×` wider linear probe input (`3C` concatenated multi-layer features vs. `C` for `*_last`) plus the extra binary foreground/background gate head; the `dinov2_last_b11_gated` control in Section 3 isolates the gate-only effect from the multi-layer `[B3, B7, B11]` gain.
- **Frozen linear readouts vs. end-to-end VLAs:** This benchmark evaluates frozen vision encoder linear/ridge readouts rather than full fine-tuned `π0`/`π0.5`/`π1` VLA models.
- **Synthetic MuJoCo color contrast:** The 4 MuJoCo primitives have clean color contrast against the tabletop, which is favorable to RGB-guided JBU upsampling compared to cluttered real-world scenes.
- **Seed coverage:** The `224×224` pixel JBU evaluation in Table 6.3 ran on seed 0 only, whereas all patch-level metrics in Tables 3.1, 3.2, and 6.2 are 5-seed means ± std.

---

## 7. Chapter 2 Checklist Status

- [x] Parallel feature extraction vs. serial loss (`P01a/b`, `P02-Real`)
- [x] Border ownership & occlusion separation (`P01a/b`, `P02a`)
- [x] Ventral (*what*) + Dorsal (*where/depth*) from a single frozen foundation backbone (`P02-Real`)
- [x] Top-down late-layer feedback gating early layers under OOD shift (`P02-Real`)
- [x] Reproducible 5-seed evaluation + hardware latency + honest failure report

**Status:** v1 perception benchmarks are locked and reproducible with the scripts, notebook, and versioned outputs in this repository.
