"""v3 figures 3-5 (noisy vs clean labels). Figs 1, 2 and 6 come from figs.py."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
R = V = RES
noisy = json.load(open(f"{R}/agg.json")); clean = json.load(open(f"{V}/clean.json"))["agg"]
models = ["PHYS", "RF", "MLP", "PINN"]; names = ["Physics only", "Random forest", "MLP", "PINN"]
x = np.arange(4); w = 0.38; cn, cc = "#d98c3f", "#4a7bb7"
fig, axs = plt.subplots(1, 2, figsize=(7, 3), dpi=300)
for i, (d, lab, col) in enumerate(((noisy, "2% flipped labels", cn), (clean, "Clean labels", cc))):
    axs[0].bar(x + (i - 0.5) * w, [d[m]["auc_ex"][0] for m in models], w, yerr=[d[m]["auc_ex"][1] for m in models], capsize=3, color=col, label=lab)
    axs[1].bar(x + (i - 0.5) * w, [100 * d[m]["violation_rate"][0] for m in models], w, yerr=[100 * d[m]["violation_rate"][1] for m in models], capsize=3, color=col, label=lab)
for ax in axs: ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7)
axs[0].set_ylim(0.5, 1.0); axs[0].set_ylabel("ROC AUC, wetter test"); axs[0].set_title("(a) Discrimination under wetter conditions", fontsize=8); axs[0].legend(fontsize=7, loc="lower left")
axs[1].set_ylabel("% of hold-out cells"); axs[1].set_title("(b) Wetness violations (fall > 0.001)", fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_models.png"); plt.close(fig)

cal_n = json.load(open(f"{R}/extra.json"))["calibration"]; cal_c = json.load(open(f"{V}/clean.json"))["cal"]
fig, axs = plt.subplots(1, 2, figsize=(7, 3.2), dpi=300)
cols = {"RF": "#d98c3f", "MLP": "#7a5195", "PINN": "#2a9d8f"}
for ax, cal, ttl in zip(axs, (cal_n, cal_c), ("(a) 2% flipped training labels", "(b) Clean training labels")):
    for mm, col in cols.items():
        b = [q for q in cal[f"{mm}_ex"] if q[0] is not None and q[2] >= 20]
        ax.plot([q[0] for q in b], [q[1] for q in b], "o-", ms=3, color=col, label=names[models.index(mm)])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(ttl, fontsize=8)
    ax.set_xlabel("Mean predicted failure probability"); ax.set_ylabel("Observed failure frequency")
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_calibration.png"); plt.close(fig)

fig, axs = plt.subplots(2, 2, figsize=(7, 6.2), dpi=300)
for r, (path, rowlab) in enumerate(((f"{R}/strength_pred.npz", "2% flipped labels"), (f"{V}/strength_pred_clean.npz", "Clean labels"))):
    sp = np.load(path)
    for cidx, (t, h, lab, lim) in enumerate((("c_true", "c_hat", "c (kPa)", (0, 320)), ("phi_true", "phi_hat", "φ (°)", (10, 50)))):
        ax = axs[r, cidx]
        for flag, col, nm in ((False, "#4a7bb7", "Fresh"), (True, "#b2182b", "Altered")):
            xs = np.concatenate([sp[f"{t}_{s}"][sp[f"alt_in_{s}"] == flag] for s in range(1, 6)])
            ys = np.concatenate([sp[f"{h}_{s}"][sp[f"alt_in_{s}"] == flag] for s in range(1, 6)])
            idx = np.random.default_rng(0).choice(len(xs), min(len(xs), 4000), replace=False)
            ax.scatter(xs[idx], ys[idx], s=2, alpha=0.3, color=col, label=nm, rasterized=True)
        ax.plot(lim, lim, "k--", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Prescribed " + lab); ax.set_ylabel("PINN " + lab); ax.set_title(f"({'abcd'[2*r+cidx]}) {rowlab}", fontsize=8)
axs[0, 0].legend(fontsize=7, markerscale=4)
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_strength_recovery.png"); plt.close(fig)
print("ok")
