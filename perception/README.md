# Perception (`v1.0`)

Multi-scale parallel ViT readout (`[early, mid, late]` in one frozen pass), top-down semantic gating, RGB-guided Joint Bilateral Upsampling (`JBU`), and calibrated classical stereo baselines.

- **Full technical report:** [report.md](report.md)

## What is inside

| What | File |
| --- | --- |
| `P00` calibrated stereo baseline (stdlib only) | [stereo.py](stereo.py) |
| `P01a` parallel raw-RGB specialist hierarchy | [hierarchy.py](hierarchy.py) |
| `P01b` distributed oriented seam binding | [module1_p01b.py](module1_p01b.py) |
| `P02a` edge-aware SGM + Left-Right Consistency | [stereo_stream.py](stereo_stream.py) |
| `P02-Real` frozen `DINOv2-S/14` MuJoCo benchmark | [experiments/ch02_real_backbone.py](experiments/ch02_real_backbone.py) |
| Pixel-sharp JBU benchmark | [experiments/ch02_pixel_sharp.py](experiments/ch02_pixel_sharp.py) |
| Colab T4 notebook (`SigLIP So400m` vs `DINOv2-L` + JBU) | [notebooks/p02_ours_vs_siglip_pi.ipynb](notebooks/p02_ours_vs_siglip_pi.ipynb) |
| JSON metrics & diagnostic charts | [results/](results/) |

## Quick visual

![OOD Benchmark Charts](results/p02-ours-vs-siglip-charts.png)

## Reproduce (from repo root)

```sh
# P00 baseline exact match (Python 3.10+ stdlib only)
python3 -m perception.stereo --seed 7 --scenes 120 --baseline-m 0.12 | diff -u perception/results/stereo-baseline.json -

# Classical stereo follow-ups
python3 -m perception.hierarchy --seed 7 --scenes 120 --baseline-m 0.12
python3 -m perception.module1_p01b --seed 7 --scenes 120 --baseline-m 0.12
python3 -m perception.stereo_stream --seed 7 --scenes 120 --baseline-m 0.12

# Frozen DINOv2-S/14 & JBU (MuJoCo 3D)
python3 -m perception.experiments.ch02_real_backbone --train-scenes 60 --eval-scenes 30 --seeds 5 \
  --save-figure perception/results/ch02-backbone-diagnostic.png
python3 -m perception.experiments.ch02_pixel_sharp --train-scenes 60 --eval-scenes 30
```
