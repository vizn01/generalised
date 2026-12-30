# 3D & 6-DoF Predictive Coding

When something blocks part of an object (like a mug's handle), a normal single-pass model has to guess the hidden pose all at once. **Predictive Coding** takes a different route:

1. Build a small **3D memory** of frozen ViT features from canonical views (**8 stereo views/obj** in MuJoCo; CAD `.ply` renders on real BOP19 LM-O).
2. Project that 3D memory onto the camera view for a candidate pose.
3. Measure the error **only on unblocked pixels** (using a Huber cap so occluders don't pull the pose off target).
4. Adjust the pose iteratively until the predicted visible view matches what the camera sees.

---

## Quick links to every file

| What | File |
| --- | --- |
| **Full technical report** | [report.md](report.md) |
| **MuJoCo Stage-1 code** (`PC-3D` vs `FF256`) | [predictive_coding_stage1.py](predictive_coding_stage1.py) |
| **Colab T4 notebook** (one-click GPU run) | [notebooks/predictive_coding_stage1_colab.ipynb](notebooks/predictive_coding_stage1_colab.ipynb) |
| **Real-world BOP19 LM-O code** (`PC-6D`, 711 Kinect objects) | [bop_lmo_benchmark.py](bop_lmo_benchmark.py) |
| **Stage-1 hero visual** (`0`-pixel hidden grasp points) | [results/pc3d-stage1-selfcal-hero.png](results/pc3d-stage1-selfcal-hero.png) |
| **Stage-1 benchmark charts** (`DINOv3-L` & `SigLIP2`) | [results/pc3d-stage1-selfcal-benchmarks.png](results/pc3d-stage1-selfcal-benchmarks.png) |
| **Stage-1 raw JSON** | [results/pc3d-stage1-selfcal-results.json](results/pc3d-stage1-selfcal-results.json) |
| **BOP19 LM-O diagnostic visual** | [results/bop-lmo-sota-diagnostic.png](results/bop-lmo-sota-diagnostic.png) |
| **BOP19 LM-O raw JSON** | [results/bop-lmo-sota-results.json](results/bop-lmo-sota-results.json) |

---

## Headline results

### 1. MuJoCo Stage-1 (`PC-3D`: 8 views/obj vs `FF256`: 64 views/obj = 8× more data)

![PC-3D Hero Visual](results/pc3d-stage1-selfcal-hero.png)
![PC-3D Benchmarks](results/pc3d-stage1-selfcal-benchmarks.png)

| Backbone (`ood_pitch_light_occ`) | Cls acc | Center XY err | Yaw err | Hidden 3D err | Within 3 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SigLIP2` (`FF256` → **`PC-3D`**) | 60.8% → **77.5%** | 9.68 → **3.11 cm** | 53.0° → **21.8°** | 6.53 → **3.95 cm** | 5.8% → **35.0%** |
| `DINOv3-L` (`FF256` → **`PC-3D`**) | **54.2%** → 52.5% | 13.71 → **6.91 cm** | 77.2° → **53.0°** | 7.27 → **6.76 cm** | 7.5% → **32.5%** |

*Trade-off:* `PC-3D` is ~20× slower (`65–81 ms/obj` vs `2.4–3.8 ms/obj` for `FF256`), and `FF256` still wins clean unoccluded yaw (`6.3–7.0°` vs `10.4–11.4°`).

### 2. Real-world `BOP19 LM-O` (`711` occluded Kinect RGB-D instances, zero pose training)

![BOP19 LM-O Diagnostic](results/bop-lmo-sota-diagnostic.png)

| Variant | `ADD(-S) 0.1d` | `AR (MSSD+MSPD)` | Med Rot | Med Trans | Speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `template_2d_retrieval` | 0.0% | 5.0% | 140.6° | 2.83 cm | **0.9 ms** |
| `predictive_coding_6d_rgb` | 1.1% | 17.5% | 103.0° | 2.53 cm | 344.4 ms |
| **`predictive_coding_6d_rgbd`** | **53.9%** | **53.1%** | **14.1°** | **0.89 cm** | 403.9 ms |

*Scope note:* Evaluated with oracle 2D `mask_visib` and `MSSD+MSPD` AR on 100 uniformly sampled BOP19 frames (vs published `FoundationPose: 78.8%` full AR including `VSD` + `CNOS` detector). Remaining failures are mainly 180° flips on uniform-color / near-symmetric shapes (`holepuncher`, `eggbox`, `cat`, `duck`).

---

## Reproduce

```sh
# MuJoCo Stage-1 (or open predictive_coding/notebooks/predictive_coding_stage1_colab.ipynb on Colab T4)
python3 -m predictive_coding.predictive_coding_stage1 --backbone vit_so400m_patch14_siglip_224.v2_webli

# Real-world BOP19 LM-O (download bop-benchmark/lmo from Hugging Face first)
python3 -m predictive_coding.bop_lmo_benchmark --data-dir /path/to/bop_lmo --max-frames 100 \
  --save-figure predictive_coding/results/bop-lmo-sota-diagnostic.png
```
