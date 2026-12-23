"""results/figure.png: the leak gap (top) and which wavelengths carry the signal (bottom)."""
import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS, REGIONS
B, O, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
bands, tra = json.load(open(RESULTS / "wheat_bands.json")), json.load(open(RESULTS / "wheat_transfer.json"))["rows"]
sat, wh = json.load(open(RESULTS / "satellite.json")), json.load(open(RESULTS / "wheat.json"))


def dumbbell(ax, names, easy, hard, labels, fmt, title, xl):
    for i, n in enumerate(names):
        a, b = np.mean(easy[n]), np.mean(hard[n])
        ax.plot([a, b], [i, i], color="#c2c2c2", lw=2, zorder=1)
        for v, c, l, side in ((a, O, labels[0], -1 if a < b else 1), (b, B, labels[1], 1 if a < b else -1)):
            ax.scatter(v, i, s=75, color=c, edgecolor="white", lw=1.5, zorder=3, label=l if i == 0 else None)
            if (abs(a - b) < .02 or (labels[1] == "new season" and n.startswith("indices"))) and c == O:
                if n.startswith("indices"): ax.annotate(fmt.format(v), (v, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK2)
                continue
            ax.annotate(fmt.format(v), (v, i), xytext=(9 * side, 0), textcoords="offset points", va="center", ha="left" if side > 0 else "right", fontsize=9, color=INK2)
    ax.set_yticks(range(len(names)), names); ax.set_ylim(len(names) - .4, -.6)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=30); ax.set_xlabel(xl)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.02, 1), fontsize=9, handletextpad=.2)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def bars(ax, names, vals, ref, reflab, fmt, title, xl):
    ax.barh(range(len(names)), vals, height=.62, color=B)
    for i, v in enumerate(vals): ax.annotate(fmt.format(v), (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
    ax.axvline(ref, color=INK2, lw=1, ls=(0, (4, 3))); ax.annotate(reflab, (ref, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_yticks(range(len(names)), names); ax.set_ylim(len(names) - .4, -.6); ax.set_xlim(0, max(max(vals), ref) * 1.15)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=22); ax.set_xlabel(xl); ax.tick_params(length=0)


def by(rows, key, **q):
    d = {}
    for r in rows:
        if all(r[k] == v for k, v in q.items()): d.setdefault(r["model"], []).append(r[key])
    return d


fig, A = plt.subplots(2, 2, figsize=(12, 9))
e, h = by(sat["scores"], "F1", split="random pixel"), by(sat["scores"], "F1", split="field held out")
dumbbell(A[0, 0], list(e), e, h, ("random pixels", "whole fields held out"), "{:.2f}", "A. Crop map from satellite: tested on new fields", "macro-F1 (higher is better)")
A[0, 0].set_xlim(-.05, 1.05); A[0, 0].set_xticks(np.arange(0, 1.01, .2))
e, h = (by(wh["scores"], "RMSE", target="N_uptake", split=s) for s in ("random row", "season held out"))
dumbbell(A[0, 1], list(e), e, h, ("random rows", "new season"), "{:.0f}", "B. Wheat nitrogen uptake: tested on a new season", "RMSE, kg N/ha (lower is better)")
t = by(tra, "RMSE", target="N_uptake", features="per-flight normalised")
for i, k in enumerate(e):
    if k in t:
        v = np.mean(t[k]); A[0, 1].scatter(v, i, s=75, color="#00b894", edgecolor="white", lw=1.5, zorder=3, label="new season, flight-normalised (exploratory)" if k == "PLS" else None)
        A[0, 1].annotate(f"{v:.0f}", (v, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK2)
A[0, 1].legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-.02, 1), fontsize=9, handletextpad=.2, columnspacing=.8)
v = [min(e[k] + h[k]) for k in e]; A[0, 1].set_xlim(min(v) - 8, max(max(e[k] + h[k]) for k in e) + 8)
R = {r["region"]: r for r in sat["region_only"]}; n = [k for k in REGIONS if k in R]
bars(A[1, 0], n, [np.mean(R[k]["F1"]) for k in n], np.mean(R["all"]["F1"]), "all bands", "{:.2f}", "C. Crop map using one wavelength region (nm) only", "macro-F1, fields held out, PLS-DA (longer is better)")
R = {r["region"]: r for r in bands["region_only"] if r["target"] == "N_uptake"}; n = [k for k in REGIONS if k in R]
bars(A[1, 1], n, [R[k]["RMSE"] for k in n], R["all"]["RMSE"], "all bands", "{:.0f}", "D. Nitrogen uptake using one wavelength region (nm) only", "RMSE, kg N/ha, field blocks held out, PLS (shorter is better)")
fig.tight_layout(h_pad=2.5, w_pad=2.5, rect=(0, .025, 1, 1)); fig.text(.01, .008, "* Not a spectral model: average uptake at each fertiliser rate. It needs the farm's fertiliser record.", fontsize=9, color=INK2); fig.savefig(RESULTS / "figure.png", dpi=160, facecolor="white")
