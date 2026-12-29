import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import sys, os, json
import numpy as np
sys.argv = ["run.py", sys.argv[1]]
exec(open(_os.path.join(ROOT, "src", "run.py")).read().split('if __name__ == "__main__":')[0])
runs = []; keeps = []
for s_ in [1, 2, 3, 4, 5]:
    k = {}; runs.append(run_seed(s_, keep=k, label_noise=0.0)); keeps.append(k)
agg = {m: {kk: (float(np.mean([r[m][kk] for r in runs])), float(np.std([r[m][kk] for r in runs]))) for kk in runs[0][m]} for m in ("PHYS", "RF", "MLP", "PINN")}
alarm = {}
for m in agg:
    for sp in ("in", "ex"):
        fl = [np.mean(k["preds"][m][sp] > 0.5) for k in keeps]
        pr = [((k["preds"][m][sp] > 0.5) & (k["y_" + sp] == 1)).sum() / max((k["preds"][m][sp] > 0.5).sum(), 1) for k in keeps]
        alarm[f"{m}_{sp}"] = dict(flagged=(float(np.mean(fl)), float(np.std(fl))), precision=(float(np.mean(pr)), float(np.std(pr))))
cal = {}
for m in ("RF", "MLP", "PINN"):
    for sp in ("in", "ex"):
        p = np.concatenate([k["preds"][m][sp] for k in keeps]); y = np.concatenate([k["y_" + sp] for k in keeps]); b = np.clip((p * 10).astype(int), 0, 9)
        cal[f"{m}_{sp}"] = [[float(p[b == i].mean()) if (b == i).any() else None, float(y[b == i].mean()) if (b == i).any() else None, int((b == i).sum())] for i in range(10)]
viol = {m: {str(t): float(np.mean([np.mean((k["preds"][m]["in"] - k["wetter"][m]) > t) for k in keeps])) for t in (1e-3, 0.01, 0.05)} for m in agg}
np.savez_compressed(_os.path.join(RES, "strength_pred_clean.npz"), **{f"{kk}_{k['seed']}": k[kk] for k in keeps for kk in ("c_true", "phi_true", "c_hat", "phi_hat", "alt_in")})
json.dump(dict(agg=agg, alarm=alarm, cal=cal, viol=viol), open(_os.path.join(RES, "clean.json"), "w"), indent=1)
for m in agg: print(m, {kk: (round(v[0], 3), round(v[1], 3)) for kk, v in agg[m].items()})
print(json.dumps({k: {a: round(b[0], 3) for a, b in v.items()} for k, v in alarm.items()})); print(viol)
