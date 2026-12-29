import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, TwoSlopeNorm

OUT = RES
m = np.load(f"{OUT}/maps.npz")
agg = json.load(open(f"{OUT}/agg.json"))
summ = json.load(open(f"{OUT}/summary.json"))
dem, slope, alt, fs, lab, ext = m["dem"], m["slope"], m["altered"], m["fs_true"], m["lab"], m["extent"]
ls = LightSource(azdeg=315, altdeg=45)
hs = ls.hillshade(dem, vert_exag=1, dx=21.1, dy=30.9)
plt.rcParams.update({"font.size": 9, "font.family": "serif"})

# Fig 1: study area
fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=300)
ax.imshow(hs, cmap="gray", extent=ext, aspect=1 / np.cos(np.radians(46.85)))
im = ax.imshow(dem, cmap="terrain", alpha=0.45, extent=ext, aspect=1 / np.cos(np.radians(46.85)))
ax.contour(np.flipud(alt.astype(float)), levels=[0.5], colors="crimson", linewidths=1.2, extent=ext, origin="lower")
ax.plot([], [], color="crimson", label="Assumed altered zone (scenario)")
ax.legend(loc="lower left", fontsize=8)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
fig.colorbar(im, ax=ax, label="Elevation (m)", shrink=0.8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_study_area.png"); plt.close(fig)

# Fig 2: FS map
fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=300)
ax.imshow(hs, cmap="gray", extent=ext, aspect=1 / np.cos(np.radians(46.85)))
fsm = np.ma.masked_where(slope < 5, np.clip(fs, 0.3, 3))
im = ax.imshow(fsm, cmap="RdYlBu", norm=TwoSlopeNorm(vcenter=1.0, vmin=0.3, vmax=3), alpha=0.75, extent=ext,
               aspect=1 / np.cos(np.radians(46.85)))
ax.contour(np.flipud(lab.astype(float)), levels=[0.5], colors="k", linewidths=1.0, extent=ext, origin="lower")
ax.plot([], [], color="k", label="Largest unstable patch (FS < 1)")
ax.legend(loc="lower left", fontsize=8)
fig.colorbar(im, ax=ax, label="Factor of safety (clipped 0.3 to 3)", shrink=0.8)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_fs_map.png"); plt.close(fig)

# Fig 3: model comparison
models = ["PHYS", "RF", "MLP", "PINN"]
names = ["Physics\nonly", "Random\nforest", "Plain\nMLP", "Physics-\ninformed NN"]
fig, axs = plt.subplots(1, 2, figsize=(7, 3), dpi=300)
x = np.arange(len(models)); w = 0.38
for i, (k, lbl) in enumerate((("auc_in", "Spatial hold-out (m 0 to 0.5)"), ("auc_ex", "Wetter extrapolation (m 0.8 to 1.0)"))):
    axs[0].bar(x + (i - 0.5) * w, [agg[mm][k][0] for mm in models], w, yerr=[agg[mm][k][1] for mm in models],
               capsize=3, label=lbl, color=["#4a7bb7", "#d98c3f"][i])
axs[0].set_xticks(x); axs[0].set_xticklabels(names, fontsize=7); axs[0].set_ylim(0.5, 1.0)
axs[0].set_ylabel("ROC AUC"); axs[0].legend(fontsize=6.5, loc="lower left"); axs[0].set_title("(a) Discrimination")
axs[1].bar(x, [100 * agg[mm]["violation_rate"][0] for mm in models], 0.6,
           yerr=[100 * agg[mm]["violation_rate"][1] for mm in models], capsize=3, color="#7a5195")
axs[1].set_xticks(x); axs[1].set_xticklabels(names, fontsize=7)
axs[1].set_ylabel("% of cells")
for xi, mm in zip(x, models):
    v = 100 * agg[mm]["violation_rate"][0]
    axs[1].text(xi, v + 1, f"{v:.1f}%", ha="center", fontsize=7); axs[1].set_title("(b) Physics violations\n(failure prob. falls when m rises)")
fig.tight_layout(); fig.savefig(f"{OUT}/supp_v2_models_noisy.png"); plt.close(fig)

# Fig 4: sensitivity
sens = summ["sensitivity"]
fig, ax = plt.subplots(figsize=(4.5, 3.2), dpi=300)
for mm, col in ((0.0, "#4a7bb7"), (0.5, "#d98c3f"), (1.0, "#b2182b")):
    rows = [r for r in sens if r["m"] == mm]
    ax.plot([r["c_alt"] for r in rows], [r["unstable_pct_altered"] for r in rows], "o-", color=col, label=f"m = {mm}")
ax.set_xlabel("Cohesion of altered rock (kPa)"); ax.set_ylabel("Altered-zone cells with FS < 1 (%)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{FIG}/fig6_sensitivity.png"); plt.close(fig)
print("done")

# Fig 5: predicted vs true strength (PINN), pooled over five seeds, hold-out cells
sp = np.load(f"{OUT}/strength_pred.npz")
fig, axs = plt.subplots(1, 2, figsize=(7, 3.2), dpi=300)
for ax, (t, h, lab, lim) in zip(axs, (("c_true", "c_hat", "Cohesion c (kPa)", (0, 320)), ("phi_true", "phi_hat", "Friction angle φ (°)", (10, 50)))):
    for alt_flag, col, nm in ((False, "#4a7bb7", "Fresh"), (True, "#b2182b", "Altered")):
        xs = np.concatenate([sp[f"{t}_{s}"][sp[f"alt_in_{s}"] == alt_flag] for s in range(1, 6)])
        ys = np.concatenate([sp[f"{h}_{s}"][sp[f"alt_in_{s}"] == alt_flag] for s in range(1, 6)])
        idx = np.random.default_rng(0).choice(len(xs), min(len(xs), 4000), replace=False)
        ax.scatter(xs[idx], ys[idx], s=2, alpha=0.3, color=col, label=nm, rasterized=True)
    ax.plot(lim, lim, "k--", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Prescribed " + lab); ax.set_ylabel("PINN " + lab)
axs[0].legend(fontsize=7, markerscale=4)
fig.tight_layout(); fig.savefig(f"{OUT}/supp_v2_strength_noisy.png"); plt.close(fig)

# Fig 6: reliability diagrams, pooled over five seeds
ex = json.load(open(f"{OUT}/extra.json"))
fig, axs = plt.subplots(1, 2, figsize=(7, 3.2), dpi=300)
cols = {"RF": "#d98c3f", "MLP": "#7a5195", "PINN": "#2a9d8f"}
for ax, sp_, ttl in zip(axs, ("in", "ex"), ("(a) Spatial hold-out (m 0 to 0.5)", "(b) Wetter extrapolation (m 0.8 to 1.0)")):
    for mm, col in cols.items():
        b = [x for x in ex["calibration"][f"{mm}_{sp_}"] if x[0] is not None and x[2] >= 20]
        ax.plot([x[0] for x in b], [x[1] for x in b], "o-", ms=3, color=col, label=names[models.index(mm)].replace("-"+chr(10), "-").replace(chr(10), " "))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted failure probability"); ax.set_ylabel("Observed failure frequency"); ax.set_title(ttl, fontsize=8)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/supp_v2_calibration_noisy.png"); plt.close(fig)
