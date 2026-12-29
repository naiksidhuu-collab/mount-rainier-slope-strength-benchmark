import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open(_os.path.join(RES, "rob.json")))
sc = ["S0_base","S1_field1","S2_field2","S3_field3","S4_field4","S5_weak","S6_east"]
lab = {"S0_base":"Base field","S1_field1":"Field 1","S2_field2":"Field 2","S3_field3":"Field 3","S4_field4":"Field 4","S5_weak":"Weak contrast","S6_east":"East-flank zone"}
noise = [0.0, 0.005, 0.01, 0.02, 0.05]; xs = [100*n for n in noise]
col = {"RF":"#1b9e77","MLP":"#d95f02","PINN":"#7570b3","PHYS":"#666666"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=300)
for m in ("RF","MLP"):
    for s in sc:
        y = [100*np.mean([r[m]["v001"] for r in R[f"{s}|{n}"]["runs"]]) for n in noise]
        axs[0].plot(xs, y, "-o", ms=2.5, lw=1, color=col[m], alpha=0.8, label=m if s == "S0_base" else None)
axs[0].set_xlabel("Training labels flipped (%)"); axs[0].set_ylabel("% of hold-out cells"); axs[0].set_title("(a) Wetness violations (fall > 0.001)", fontsize=8); axs[0].legend(fontsize=7)
for m in ("PHYS","RF","MLP","PINN"):
    for s in sc:
        y = [np.mean([r[m]["auc_ex"] for r in R[f"{s}|{n}"]["runs"]]) for n in noise]
        axs[1].plot(xs, y, "-o" if m != "PHYS" else "--", ms=2.5, lw=1, color=col[m], alpha=0.8, label=(m if m != "PHYS" else "PHYS (untrained)") if s == "S0_base" else None)
axs[1].set_xlabel("Training labels flipped (%)"); axs[1].set_ylabel("ROC AUC, wetter test"); axs[1].set_title("(b) Discrimination under wetter conditions", fontsize=8); axs[1].legend(fontsize=7, loc="lower left")
for a in axs: a.set_xticks(xs); a.set_xticklabels(["0","0.5","1","2","5"]); a.tick_params(labelsize=7); a.xaxis.label.set_size(8); a.yaxis.label.set_size(8)
plt.tight_layout(); plt.savefig(_os.path.join(FIG, "fig7_robustness.png"))
