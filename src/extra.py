"""Extra analyses for the revision. Uses run.py's functions (seeded before network creation)."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import sys, json, os
import numpy as np
sys.argv = ["run.py", sys.argv[1]]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")).read().split('if __name__ == "__main__":')[0]
exec(src)
os.makedirs(OUT, exist_ok=True)
seeds = [1, 2, 3, 4, 5]
runs, keeps = [], []
for s_ in seeds:
    k = {}; runs.append(run_seed(s_, keep=k)); keeps.append(k)
agg = {m: {kk: (float(np.mean([r[m][kk] for r in runs])), float(np.std([r[m][kk] for r in runs]))) for kk in runs[0][m]}
       for m in ("PHYS", "RF", "MLP", "PINN")}
ex = {"agg": agg, "pos": [(r["n_pos_train"], r["pos_rate_in"], r["pos_rate_ex"]) for r in runs]}
# strength errors by zone and constant baselines
def mae(a, b): return float(np.mean(np.abs(a - b)))
zone = {}
for name, sel in (("all", lambda k: np.ones_like(k["alt_in"], bool)), ("altered", lambda k: k["alt_in"]), ("fresh", lambda k: ~k["alt_in"])):
    rows = []
    for k in keeps:
        m_ = sel(k)
        rows.append(dict(n=int(m_.sum()),
                         pinn_c=mae(k["c_hat"][m_], k["c_true"][m_]), pinn_phi=mae(k["phi_hat"][m_], k["phi_true"][m_]),
                         fresh_c=mae(150.0, k["c_true"][m_]), fresh_phi=mae(35.0, k["phi_true"][m_]),
                         mid_c=mae(150.0, k["c_true"][m_]), mid_phi=mae(30.0, k["phi_true"][m_])))
    zone[name] = {kk: (float(np.mean([r[kk] for r in rows])), float(np.std([r[kk] for r in rows]))) for kk in rows[0]}
ex["zone"] = zone
# calibration (pooled over seeds), 10 equal-width bins
cal = {}
for m in ("PHYS", "RF", "MLP", "PINN"):
    for sp in ("in", "ex"):
        p = np.concatenate([k["preds"][m][sp] for k in keeps]); y = np.concatenate([k["y_" + sp] for k in keeps])
        b = np.clip((p * 10).astype(int), 0, 9)
        cal[f"{m}_{sp}"] = [[float(p[b == i].mean()) if (b == i).any() else None,
                             float(y[b == i].mean()) if (b == i).any() else None, int((b == i).sum())] for i in range(10)]
ex["calibration"] = cal
# label-count sweep (PINN strength recovery only; same seeds; extras not needed)
sweep = {}
for n in (1000, 3000, 10000, 30000):
    rr = []
    for s_ in seeds:
        r = run_seed(s_, n_train=n)
        rr.append(dict(c_mae=r["PINN"]["c_mae"], phi_mae=r["PINN"]["phi_mae"], auc_in=r["PINN"]["auc_in"],
                       auc_ex=r["PINN"]["auc_ex"], n_pos=r["n_pos_train"]))
    sweep[n] = {kk: (float(np.mean([x[kk] for x in rr])), float(np.std([x[kk] for x in rr]))) for kk in rr[0]}
    print("sweep", n, sweep[n], flush=True)
ex["sweep"] = sweep
np.savez_compressed(f"{OUT}/strength_pred.npz", **{f"{kk}_{k['seed']}": k[kk] for k in keeps for kk in ("c_true", "phi_true", "c_hat", "phi_hat", "alt_in")})
json.dump(ex, open(f"{OUT}/extra.json", "w"), indent=1)
print(json.dumps({"agg": agg, "zone": zone}, indent=1))
