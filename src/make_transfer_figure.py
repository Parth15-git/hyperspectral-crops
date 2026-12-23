"""results/figure_transfer.png: scaling a new flight by itself, matched and unmatched plot mix, by held-out season."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS
INK2 = "#666666"; d = json.load(open(RESULTS / "transfer_wheat.json"))
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": "#191919", "ytick.color": INK2})
fig, A = plt.subplots(1, 2, figsize=(12, 5)); B = (("C own flight|mixed", "scaled by itself, usual mix of fertiliser rates", "#257de0"), ("C own flight|single", "scaled by itself, one fertiliser rate per field", "#f47230"), ("E 12 reference plots|single", "scaled by 12 reference plots", "#00b894"))
for ax, t, u, f, title in ((A[0], "N_uptake", "RMSE, kg N/ha (lower is better)", "{:.0f}", "Nitrogen uptake: self-scaling breaks, most in 2022 and 2023"), (A[1], "grain_yield", "RMSE, t/ha (lower is better)", "{:.1f}", "Grain yield: it does not break")):
    for i, h in enumerate(("2021", "2022", "2023")):
        for j, (k, l, c) in enumerate(B):
            v = np.mean(d[t][h][k]); x = i + (j - 1) * .26; ax.bar(x, v, .24, color=c, label=l if i == 0 else None); ax.annotate(f.format(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK2)
        v = np.mean(d[t][h]["mean predictor|single"]); ax.plot([i - .4, i + .4], [v, v], color="#191919", lw=1.2, ls=(0, (4, 3)), label="guess the training average" if i == 0 else None)
    ax.set_xticks(range(3), [f"{h} held out" for h in ("2021", "2022", "2023")]); ax.tick_params(length=0); ax.set_ylabel(u); ax.set_title(title, loc="left", fontweight="bold", fontsize=11); ax.yaxis.grid(True, color="#e7e7e7", lw=.8); ax.set_axisbelow(True)
h, l = A[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, frameon=False, loc="lower center", fontsize=9); fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(RESULTS / "figure_transfer.png", dpi=150, facecolor="white")
