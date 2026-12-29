# Can sparse slope-failure labels constrain rock-mass strength?

Code, results and figures for the manuscript *"Can sparse slope-failure labels constrain rock-mass strength? Label noise, physical consistency and strength identifiability in a synthetic-truth benchmark at Mount Rainier"* by Siddu Boda (version 4, prepared for Computers & Geosciences; not yet peer reviewed).

> **Important:** this is a synthetic-truth benchmark. The terrain is real (Copernicus GLO-30 DEM), but the rock strengths (cohesion, friction angle), the altered zones and the failure labels are **assumed, not measured**. The results test modelling methods. They are not an assessment of the real stability of Mount Rainier.

## What it does

- Builds a reference infinite-slope factor of safety (FS) on the Mount Rainier DEM from a prescribed Mohr–Coulomb strength field.
- Trains a random forest, a multilayer perceptron (MLP) and a physics-informed neural network (PINN, which predicts c and φ and passes them through the FS equation) on 3000 sparse failure labels, and compares them with an untrained physics-only baseline.
- Scores them on a spatial hold-out and a wetter (higher pore-pressure) extrapolation over five seeds: ROC AUC, Brier score, recall, precision, calibration and the rate at which predicted failure probability wrongly falls as pore pressure rises.
- Varies label noise (0–5% of labels flipped), the PINN's probability mapping and output range, the number of labels, and the synthetic strength field (seven variants), and compares PINN strengths with a constant fitted to the same labels.

## Key results (mean of five runs)

- Flipping 2% of labels made about half of the labelled failures false (47–86% across seven strength fields).
- Random-forest and MLP wetness violations: 2–5% of hold-out cells with clean labels, 12–18% with 0.5% flipped, 23–35% with 2% flipped, in every field.
- With clean labels the PINN had the highest mean wetter-test AUC in six of seven fields (0.948 in the base field); with 1% or more flipped it fell below the untrained baseline in most fields, and the random forest was the most robust trained model.
- With clean labels the PINN estimated altered-rock cohesion better than a fitted constant where the strength contrast was strong (29–64 vs 71–81 kPa error), but friction-angle errors were 7–11° in every field.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/run.py` | Terrain, synthetic strength field, the four models, sensitivity and runout. Writes `summary.json`, `agg.json`, `maps.npz` (2% flipped labels). |
| `src/extra.py` | Calibration bins, constant baselines, label-number sweep and stored strength predictions for the 2% case (`extra.json`, `strength_pred.npz`). |
| `src/clean.py` | All models with clean labels (`clean.json`, `strength_pred_clean.npz`). |
| `src/exp3.py` | Label audit, precision, violation thresholds, PINN variants (τ, φ range), fitted-constant baseline, clean-label sweep (`exp3.json`). |
| `src/rob.py`, `src/pinnb_snip.py` | Robustness: five noise levels × seven strength fields (`rob.json`). `summ.py` prints a summary (`rob_summary.json`). |
| `src/figs.py` | Figs 1, 2 and 6 (needs `maps.npz` from `run.py`). |
| `src/figs_v3.py` | Figs 3–5. |
| `src/fig7.py` | Fig 7. |
| `results/` | Result files used in the manuscript. |
| `figures/` | Figs 1–7 as in the manuscript. |
| `archive/v1/` | Code and results of the first preprint version, kept for reference. |

Paper element to source: Table 1 → `agg.json`, `clean.json`, `exp3.json`; Table 2 → `exp3.json`, `extra.json`; Table 3 → `exp3.json`; Table 4 → `extra.json`, `exp3.json`; Tables 5–6 → `rob.json`.

## Reproduce

```bash
pip install -r requirements.txt
DEM=path/to/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif
python src/run.py $DEM
python src/extra.py $DEM
python src/clean.py $DEM
python src/exp3.py $DEM
python src/rob.py $DEM
python src/figs.py && python src/figs_v3.py && python src/fig7.py
```

Five runs of all models for one setting take about 12 s on four CPU cores; the label-number sweeps take longest. No GPU is needed.

The DEM is the Copernicus GLO-30 DEM (European Space Agency and Airbus, https://doi.org/10.5270/ESA-c5d3d65). It is not included here; the tile `Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif` is freely available from the public `copernicus-dem-30m` bucket on AWS.

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.10, PyTorch 2.16 (CPU), rasterio 1.5 and Matplotlib 3.11.

## Licence

MIT (see `LICENSE`).

## Disclosure

Claude (Anthropic) was used to write the analysis code, draft and edit the text, run the analyses and check the references. The author reviewed the work and takes responsibility for it.
