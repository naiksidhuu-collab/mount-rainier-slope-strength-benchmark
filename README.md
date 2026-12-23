# Can sparse slope-failure labels constrain rock-mass strength?

Code and results for the preprint *"Can sparse slope-failure labels constrain rock-mass strength? A synthetic-truth benchmark of physics-informed and data-driven models on the hydrothermally altered edifice of Mount Rainier"* by Siddu Boda.

> **Important:** this is a synthetic-truth benchmark. The terrain is real (Copernicus GLO-30 DEM), but the rock strengths (cohesion, friction angle), the altered zone and the failure labels are **assumed, not measured**. The results test modelling methods. They are not an assessment of the real stability of Mount Rainier. The preprint has not been peer reviewed.

## What it does

- Builds a reference infinite-slope factor of safety (FS) on the Mount Rainier DEM from a prescribed Mohr–Coulomb strength field.
- Trains four models on 3000 sparse, noisy labels: physics-only baseline, random forest, MLP and a physics-informed neural network (PINN) that predicts c and φ.
- Scores them on a spatial hold-out and a wetter (higher pore-pressure) extrapolation over five seeds: ROC AUC, Brier score, recall, and the rate at which predicted failure probability wrongly falls as pore pressure rises.
- Runs a sensitivity analysis on altered-rock cohesion and an order-of-magnitude LAHARZ runout estimate.

## Key results (mean ± SD, 5 seeds)

| Model | AUC hold-out | AUC wetter | Violation rate |
| --- | --- | --- | --- |
| Physics only | 0.859 ± 0.007 | 0.804 ± 0.003 | 0% |
| Random forest | 0.972 ± 0.012 | 0.890 ± 0.045 | 24.3% |
| MLP | 0.938 ± 0.006 | 0.748 ± 0.041 | 30.1% |
| PINN | 0.935 ± 0.024 | 0.771 ± 0.033 | 0% |

The PINN did not recover strength (cohesion MAE 89 kPa, friction-angle MAE 15°). Full numbers are in `results/`.

## Files

- `run.py`: analysis (terrain, synthetic strength field, models, sensitivity, runout). Writes `summary.json`, `agg.json` and `maps.npz` to `/tmp/work/out`.
- `figs.py`: makes Figs 1–4 from those outputs.
- `results/`: the result files used in the paper.
- `figures/`: Figs 1–4.

## Reproduce

```bash
pip install numpy scipy scikit-learn torch rasterio matplotlib
python run.py path/to/copernicus_glo30_dem_covering_mount_rainier.tif
python figs.py
```

The DEM is the Copernicus GLO-30 DEM (ESA, https://doi.org/10.5270/ESA-c5d3d65). It is not included here; download the tile(s) covering 46.75–46.95° N, 121.62–121.90° W.

## Disclosure

Claude (Anthropic) was used to write the analysis code, draft and edit the text, and check the references.
