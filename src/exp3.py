"""v3 experiments: label noise, probability-mapping temperature, friction bounds, fitted constant strength,
precision / alarm rate, and violation magnitudes."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import sys, os, json
import numpy as np
sys.argv = ["run.py", sys.argv[1]]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")).read().split('if __name__ == "__main__":')[0])
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, brier_score_loss
OUT3 = RES; os.makedirs(OUT3, exist_ok=True)
seeds = [1, 2, 3, 4, 5]
tt = lambda a: torch.tensor(a, dtype=torch.float32)

# ---- part 1: baseline runs with full predictions kept
keeps = []
for s_ in seeds:
    k = {}; run_seed(s_, keep=k); keeps.append(k)
part1 = {"label_audit": [], "alarm": {}, "viol": {}}
for k in keeps:
    y, fs = k["y_tr"], k["fs_tr"]
    true_pos = fs < 1
    part1["label_audit"].append(dict(labelled_pos=int(y.sum()), true_pos=int(true_pos.sum()),
                                     false_pos=int(((y == 1) & ~true_pos).sum()), false_neg=int(((y == 0) & true_pos).sum())))
for m in ("PHYS", "RF", "MLP", "PINN"):
    for sp in ("in", "ex"):
        flagged, prec = [], []
        for k in keeps:
            f = k["preds"][m][sp] > 0.5; y = k["y_" + sp]
            flagged.append(f.mean()); prec.append((f & (y == 1)).sum() / f.sum() if f.sum() else float("nan"))
        part1["alarm"][f"{m}_{sp}"] = dict(flagged=(float(np.mean(flagged)), float(np.std(flagged))),
                                           precision=(float(np.nanmean(prec)), float(np.nanstd(prec))))
    d = np.concatenate([k["preds"][m]["in"] - k["wetter"][m] for k in keeps])  # positive = probability fell
    per = [np.mean((k["preds"][m]["in"] - k["wetter"][m]) > t) for k in keeps for t in ()]  # placeholder
    rates = {str(t): (float(np.mean([np.mean((k["preds"][m]["in"] - k["wetter"][m]) > t) for k in keeps])),
                      float(np.std([np.mean((k["preds"][m]["in"] - k["wetter"][m]) > t) for k in keeps]))) for t in (1e-3, 0.01, 0.05)}
    v = d[d > 1e-3]
    part1["viol"][m] = dict(rates=rates, median_fall=float(np.median(v)) if len(v) else 0.0,
                            p90_fall=float(np.percentile(v, 90)) if len(v) else 0.0)
print(json.dumps(part1, indent=1), flush=True)

# ---- part 2: PINN variants
class PINNb(nn.Module):
    def __init__(self, nin, phi_lo, phi_hi, const=False):
        super().__init__(); self.const = const; self.lo, self.hi = phi_lo, phi_hi
        self.body = MLP(nin, 2) if not const else None
        if const: self.w = nn.Parameter(torch.zeros(2))
    def params(self, x):
        o = self.w.expand(x.shape[0], 2) if self.const else self.body(x)
        return 300.0 * torch.sigmoid(o[:, 0]), self.lo + (self.hi - self.lo) * torch.sigmoid(o[:, 1])
    def fs(self, x, beta, m):
        c, phi = self.params(x); b = torch.deg2rad(beta.clamp(0.5, 89.0))
        return c / (GAMMA * Z * torch.cos(b) * torch.sin(b)) + (1 - m * GAMMA_W / GAMMA) * torch.tan(torch.deg2rad(phi)) / torch.tan(b)

def pinn_variant(seed, noise=0.02, tau=0.05, phi=(15.0, 45.0), n_train=3000, const=False):
    rng = np.random.default_rng(seed)
    tr_idx = flat_idx[block[flat_idx] == 0]; te_idx = flat_idx[block[flat_idx] == 1]
    p_tr, m_tr, fs_tr, y_tr = make_set(rng, tr_idx, n_train, 0.0, 0.5, noise)
    p_in, m_in, fs_in, y_in = make_set(rng, te_idx, 20000, 0.0, 0.5, 0.0)
    p_ex, m_ex, fs_ex, y_ex = make_set(rng, te_idx, 20000, 0.8, 1.0, 0.0)
    Str, Sin, Sex = standardise(F_all[p_tr], F_all[p_in], F_all[p_ex])
    torch.manual_seed(seed)
    net = PINNb(Str.shape[1], *phi, const=const)
    bce = nn.BCEWithLogitsLoss(); ytt = tt(y_tr); btr, mtr = tt(slope.ravel()[p_tr]), tt(m_tr)
    train_torch(net, lambda: bce((1 - net.fs(tt(Str), btr, mtr)) / tau, ytt), seed=seed)
    with torch.no_grad():
        def g(S, p, m):
            f = net.fs(tt(S), tt(slope.ravel()[p]), tt(m)); return torch.sigmoid((1 - f) / tau).numpy(), f.numpy()
        pi, fsi = g(Sin, p_in, m_in); pe, fse = g(Sex, p_ex, m_ex)
        c_hat, phi_hat = [a.numpy() for a in net.params(tt(Sin))]
    ct, pt, alt = c_true.ravel()[p_in], phi_true.ravel()[p_in], altered.ravel()[p_in]
    fl_e = pe > 0.5
    return dict(auc_in=roc_auc_score(y_in, pi), auc_ex=roc_auc_score(y_ex, pe),
                brier_in=brier_score_loss(y_in, pi), brier_ex=brier_score_loss(y_ex, pe),
                recall_ex=float((fl_e & (y_ex == 1)).sum() / y_ex.sum()), flagged_ex=float(fl_e.mean()),
                precision_ex=float((fl_e & (y_ex == 1)).sum() / max(fl_e.sum(), 1)),
                c_mae=float(np.abs(c_hat - ct).mean()), phi_mae=float(np.abs(phi_hat - pt).mean()),
                c_mae_alt=float(np.abs(c_hat - ct)[alt].mean()), phi_mae_alt=float(np.abs(phi_hat - pt)[alt].mean()),
                c_mae_fresh=float(np.abs(c_hat - ct)[~alt].mean()), phi_mae_fresh=float(np.abs(phi_hat - pt)[~alt].mean()),
                fs_rmse_in=float(np.sqrt(np.mean((np.clip(fsi, 0, 5) - np.clip(fs_in, 0, 5)) ** 2))),
                phi_at_lo=float(np.mean(phi_hat < phi[0] + 0.5)), c_mean=float(c_hat.mean()), phi_mean=float(phi_hat.mean()),
                n_pos=int(y_tr.sum()))

def agg(rows): return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
configs = {}
for noise in (0.02, 0.0):
    for tau in (0.05, 0.2):
        for phi in ((15.0, 45.0), (5.0, 55.0)):
            key = f"noise{noise}_tau{tau}_phi{int(phi[0])}-{int(phi[1])}"
            configs[key] = agg([pinn_variant(s_, noise, tau, phi) for s_ in seeds]); print(key, {k: round(v[0], 3) for k, v in configs[key].items()}, flush=True)
for noise in (0.02, 0.0):
    key = f"CONST_noise{noise}"
    configs[key] = agg([pinn_variant(s_, noise, 0.05, (15.0, 45.0), const=True) for s_ in seeds]); print(key, {k: round(v[0], 3) for k, v in configs[key].items()}, flush=True)
sweep0 = {}
for n in (1000, 3000, 10000, 30000):
    sweep0[n] = agg([pinn_variant(s_, 0.0, 0.05, (15.0, 45.0), n_train=n) for s_ in seeds]); print("sweep0", n, {k: round(v[0], 3) for k, v in sweep0[n].items()}, flush=True)
json.dump(dict(part1=part1, configs=configs, sweep_noise0=sweep0), open(f"{OUT3}/exp3.json", "w"), indent=1)
