# Neural Ego↔Allo Spatial Memory & Active Vision (`v1.3`)

Incremental 5-step MuJoCo implementation of the **Byrne, Becker & Burgess (2007)** spatial memory circuit: `PW ↔ RSC(HD) ↔ [BVCs ↔ PR ↔ CA3]` plus translational velocity gating for mental navigation and closed-loop active vision (`0 px` start occlusion).

- **Full technical report:** [report.md](report.md)

## What is inside

| Step | What | File |
| --- | --- | --- |
| Core | Full neural circuit (`PW`, `RSC`, `HD`, `BVCs`, `PR`, `CA3`, translation gate) | [bbb_ego_allo.py](bbb_ego_allo.py) |
| Step 1 | `PW ↔ RSC(HD) ↔ BVCs` coordinate transform & thresholded summation | [experiments/bbb_step1_pw_rsc_bvc.py](experiments/bbb_step1_pw_rsc_bvc.py) |
| Step 2 | `HD` ring attractor + visual anchoring + VOR bias adaptation | [experiments/bbb_step2_hd_ring_attractor.py](experiments/bbb_step2_hd_ring_attractor.py) |
| Step 3a | Perirhinal object identity (`PR ↔ BVCs`) & 180° symmetry breaking | [experiments/bbb_step3a_bvc_pr.py](experiments/bbb_step3a_bvc_pr.py) |
| Step 3b | Hippocampal `CA3` recurrent attractor ("remembering the past") | [experiments/bbb_step3b_ca3_memory.py](experiments/bbb_step3b_ca3_memory.py) |
| Step 4 | Translational velocity gating ("imagining the future") | [experiments/bbb_step4_mental_navigation.py](experiments/bbb_step4_mental_navigation.py) |
| Step 5 | Closed-loop active vision ("remember → imagine → move → see") | [experiments/bbb_step5_active_vision.py](experiments/bbb_step5_active_vision.py) |
| Results | Step 1–5 JSON metrics & diagnostic plots | [results/](results/) |

## Quick visual

![Step 5 Active Vision](results/bbb-step5-active-vision.png)

## Reproduce (from repo root)

```sh
python3 -m spatial_memory.experiments.bbb_step1_pw_rsc_bvc
python3 -m spatial_memory.experiments.bbb_step2_hd_ring_attractor
python3 -m spatial_memory.experiments.bbb_step3a_bvc_pr
python3 -m spatial_memory.experiments.bbb_step3b_ca3_memory
python3 -m spatial_memory.experiments.bbb_step4_mental_navigation
python3 -m spatial_memory.experiments.bbb_step5_active_vision
```
