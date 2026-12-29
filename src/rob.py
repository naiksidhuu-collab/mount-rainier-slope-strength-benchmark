"""v4 robustness: label-noise levels (0, 0.5, 1, 2, 5%) and alternative synthetic strength fields
(new random-field realisations, weaker strength contrast, different altered zone)."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["run.py", sys.argv[1]] + sys.argv[2:]
exec(open(os.path.join(HERE, "run.py")).read().split('if __name__ == "__main__":')[0])
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, brier_score_loss
tt = lambda a: torch.tensor(a, dtype=torch.float32)
exec(open(os.path.join(HERE, "pinnb_snip.py")).read())   # PINNb and pinn_variant (fitted-constant baseline) from exp3.py
OUT4 = RES; os.makedirs(OUT4, exist_ok=True)

SCEN = {
    "S0_base":     dict(field=0, zone="west", alt=(30.0, 25.0)),
    "S1_field1":   dict(field=1, zone="west", alt=(30.0, 25.0)),
    "S2_field2":   dict(field=2, zone="west", alt=(30.0, 25.0)),
    "S3_field3":   dict(field=3, zone="west", alt=(30.0, 25.0)),
    "S4_field4":   dict(field=4, zone="west", alt=(30.0, 25.0)),
    "S5_weak":     dict(field=0, zone="west", alt=(80.0, 30.0)),
    "S6_east":     dict(field=0, zone="east", alt=(30.0, 25.0)),
}
def set_scenario(field, zone, alt):
    global altered, c_true, phi_true
    lo, hi = (200, 320) if zone == "west" else (40, 160)
    a = (dem > 2700) & (azim > lo) & (azim < hi)
    altered = ndimage.gaussian_filter(a.astype(float), 8) > 0.5
    nz = ndimage.gaussian_filter(np.random.default_rng(field).standard_normal(dem.shape), 15); nz /= nz.std()
    c_true = np.where(altered, alt[0], FRESH_C) * np.exp(0.25 * nz)
    phi_true = np.where(altered, alt[1], FRESH_PHI) + 2.0 * nz
    return float(altered[valid].mean())

def one(seed, noise):
    k = {}; r = run_seed(seed, keep=k, label_noise=noise)
    out = {"n_lab_pos": int(k["y_tr"].sum()), "false_share": float(((k["y_tr"] == 1) & (k["fs_tr"] >= 1)).sum() / max(k["y_tr"].sum(), 1)),
           "base_ex": float(k["y_ex"].mean())}
    for m in ("PHYS", "RF", "MLP", "PINN"):
        p, pe, w = k["preds"][m]["in"], k["preds"][m]["ex"], k["wetter"][m]; f = pe > 0.5
        d = dict(auc_in=r[m]["auc_in"], auc_ex=r[m]["auc_ex"], brier_ex=r[m]["brier_ex"], recall_ex=r[m]["recall_ex"],
                 v001=float(np.mean(p - w > 1e-3)), v05=float(np.mean(p - w > 0.05)),
                 flagged_ex=float(f.mean()), precision_ex=float((f & (k["y_ex"] == 1)).sum() / f.sum()) if f.sum() else float("nan"))
        if m == "PINN":
            e_c, e_p, alt = np.abs(k["c_hat"] - k["c_true"]), np.abs(k["phi_hat"] - k["phi_true"]), k["alt_in"]
            d.update(c_mae=float(e_c.mean()), phi_mae=float(e_p.mean()), c_mae_alt=float(e_c[alt].mean()), phi_mae_alt=float(e_p[alt].mean()))
        out[m] = d
    cst = pinn_variant(seed, noise, 0.05, (15.0, 45.0), const=True)
    out["CONST"] = {kk: cst[kk] for kk in ("c_mae", "phi_mae", "c_mae_alt", "phi_mae_alt", "c_mean", "phi_mean")}
    return out

plan = [(s, n) for s in SCEN for n in (0.0, 0.005, 0.01, 0.02, 0.05)]
if len(sys.argv) > 2: plan = plan[:int(sys.argv[2])]
res = json.load(open(f"{OUT4}/rob.json")) if os.path.exists(f"{OUT4}/rob.json") else {}
for sc, noise in plan:
    key = f"{sc}|{noise}"
    if key in res: continue
    frac = set_scenario(**SCEN[sc]); t0 = time.time()
    res[key] = dict(altered_frac=frac, runs=[one(s_, noise) for s_ in (1, 2, 3, 4, 5)])
    json.dump(res, open(f"{OUT4}/rob.json", "w"))
    R = res[key]["runs"]
    print(key, f"{time.time()-t0:.0f}s alt={frac:.3f} false={np.mean([r['false_share'] for r in R]):.2f}",
          {m: (round(np.mean([r[m]['auc_ex'] for r in R]), 3), round(np.mean([r[m]['v001'] for r in R]), 3)) for m in ("PHYS", "RF", "MLP", "PINN")},
          "PINN c/phi", round(np.mean([r['PINN']['c_mae'] for r in R]), 1), round(np.mean([r['PINN']['phi_mae'] for r in R]), 1),
          "CONST", round(np.mean([r['CONST']['c_mae'] for r in R]), 1), round(np.mean([r['CONST']['phi_mae'] for r in R]), 1), flush=True)
