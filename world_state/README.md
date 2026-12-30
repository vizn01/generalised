# WorldState & Object Files (`v1.2`)

Spatially indexed **Kahneman Object Files**, open-set `unknown_obstacle` tracking, metric 3D bounding boxes, vertical `ON_TOP_OF` support graphs, and short-horizon collision rollouts evaluated on an **8-axis MuJoCo 3D diagnostic suite**.

- **Full technical report:** [report.md](report.md)

## What is inside

| What | File |
| --- | --- |
| `WorldState v1` tracker (class-keyed baseline) | [world_state.py](world_state.py) |
| Dormant memory persistence (`P03b`) | [module3_p03b.py](module3_p03b.py) |
| Dual `Ego ↔ Allo` scene graph (`v1`) | [ego_allo.py](ego_allo.py) |
| **`WorldState v2`** (geometry-first Object Files + physics rollout) | [world_state_v2.py](world_state_v2.py) |
| 8-axis embodied diagnostic suite (`32` MuJoCo tasks) | [embodied_diagnostic.py](embodied_diagnostic.py) |
| Local deterministic `v1` vs `v2` verifier | [test_world_state_v2.py](test_world_state_v2.py) |
| Colab T4 notebook (`SigLIP2 So400m` + `Qwen/Qwen3-4B`) | [notebooks/embodied_diagnostic_qwen3_v2.ipynb](notebooks/embodied_diagnostic_qwen3_v2.ipynb) |
| JSON metrics & diagnostic chart | [results/](results/) |

## Quick visual

![WorldState v1 vs v2 vs Oracle](results/embodied-diagnostic-v2-chart.png)

## Reproduce (from repo root)

```sh
# Local deterministic check (DINOv2-S/14 -> 96.9%, 31/32)
python3 -m world_state.test_world_state_v2 --train-scenes 48
```

For the full `SigLIP2 So400m` + `Qwen/Qwen3-4B` benchmark (`46.9% → 87.5%`, matching Oracle GT), open [notebooks/embodied_diagnostic_qwen3_v2.ipynb](notebooks/embodied_diagnostic_qwen3_v2.ipynb) on Colab T4.
