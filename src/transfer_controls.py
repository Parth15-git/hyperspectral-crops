"""EXPLORATORY controls: do a few local labels help because of the old model, or would the labels alone do as well?"""
import transfer_wheat as W, transfer_enmap as M
from common import *
import json
import pandas as pd
from sklearn.metrics import balanced_accuracy_score


def wheat():
    S = W.load(); out = {}
    for target in ("N_uptake", "grain_yield"):
        for held in W.SEASONS:
            tr = [q for q in W.SEASONS if q != held]; T = S[held]; rate, y = T["t"].rate.values, T["t"][target].values
            A_ = np.concatenate([S[q]["X"].reshape(-1, S[q]["X"].shape[-1]) for q in tr]); src = (A_.mean(0), A_.std(0))
            fitA = W.Fit([(q, W.z(S[q]["X"], src), S[q]["t"][target].values) for q in tr]); pA = fitA(W.z(T["X"], src))
            look = pd.concat([S[q]["t"] for q in tr]).groupby("rate")[target].mean()[rate].values; R = {}
            for draw in range(W.DRAWS):
                rng = np.random.default_rng(draw); o = {n: rng.permutation(np.flatnonzero(rate == n)) for n in W.RATES}     # same draws as the main run's held season is not needed here
                i = np.concatenate([o[n][:4] for n in W.RATES]); k = np.setdiff1d(np.arange(len(y)), np.concatenate([o[n][:8] for n in W.RATES]))
                rm = lambda p: float(np.sqrt(np.mean((p[k] - y[k]) ** 2)))
                for n, p in {"old model + 12 labels": pA + (y[i] - pA[i]).mean(), "fertiliser lookup + 12 labels": look + (y[i] - look[i]).mean(),
                             "average of 12 labels": np.full(len(y), y[i].mean()), "rate averages of 12 labels": pd.Series(y[i]).groupby(rate[i]).mean()[rate].values}.items(): R.setdefault(n, []).append(rm(p))
            out[f"{target}|{held}"] = R; print(target, held, {n: round(float(np.mean(v)), 2) for n, v in R.items()}, flush=True)
    return out


def enmap():
    O, crops, _ = M.load(); out = {}
    for a, b in ((2023, 2024), (2024, 2023)):
        S, T = O[a], O[b]; src = M.stats(S["X"]); XA, XT = (S["X"] - src[0]) / src[1], (T["X"] - src[0]) / src[1]; R = {}
        _, best = M.model(XA, S["y"], S["f"]); days = np.unique(T["day"])
        for draw in range(M.DRAWS):
            rng = np.random.default_rng(draw)
            for c in crops: rng.permutation(1)
            for n in (3, 5):
                i = np.concatenate([rng.permutation(np.flatnonzero((T["day"] == k) & (T["y"] == c)))[:n] for k in days for c in crops])
                free = ~np.isin(T["f"], T["f"][i]); f = lambda m: float(balanced_accuracy_score(T["y"][free], m.predict(XT[free]))); L = lambda: LogisticRegression(C=best[1], class_weight="balanced", max_iter=1000)
                w = np.r_[np.ones(len(XA)), np.full(len(i), len(XA) / (4 * len(i)))]
                R.setdefault(f"{n} per crop: new labels only", []).append(f(L().fit(XT[i], T["y"][i])))
                R.setdefault(f"{n} per crop: old year + new labels", []).append(f(L().fit(np.vstack([XA, XT[i]]), np.r_[S["y"], T["y"][i]], sample_weight=w)))
        out[f"{a}->{b}"] = R; print(a, b, {n: round(float(np.mean(v)), 3) for n, v in R.items()}, flush=True)
    return out


if __name__ == "__main__": json.dump({"wheat": wheat(), "enmap": enmap()}, open(RESULTS / "transfer_controls.json", "w"), indent=1)
