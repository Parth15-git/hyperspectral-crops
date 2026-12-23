"""Experiment 1 of docs/PREREG_transfer.md: does scaling a new flight by its own spectra survive a different plot mix?"""
import json
from common import *
import pandas as pd
from wheat import SafeUnpickler, W, NCOL
from fetch_benchmark import D

SEASONS, RATES, DRAWS, ALPHAS = (2021, 2022, 2023), (100, 200, 350), 20, (0.3, 3, 30, 300, 3000)


def load():
    """season -> dict(X: flights x plots x bands (log reflectance), truth table). Plots without truth are dropped."""
    with open(W / "info/wavelengths.pickle", "rb") as f: wl = np.array(SafeUnpickler(f).load()["VNIR"], float)
    edges = np.arange(420, 951, 10.0); S = {}
    for y in SEASONS:
        g = pd.read_csv(W / f"info/ground_truth_selected_reindexed_{y}.csv", encoding="utf-8-sig")
        t = pd.DataFrame(dict(rate=g["Nrate"], N_uptake=pd.to_numeric(g[NCOL[y]], errors="coerce"), grain_yield=pd.to_numeric(g["GrainYield"], errors="coerce")))
        ok = t.notna().all(axis=1).values; X = []
        for d in [d for d in D if d.startswith(str(y - 2000))]:
            v = np.load(W / f"stats_by_plot/VNIR_{d}_mean.npy")[ok]
            X.append(np.column_stack([v[:, (wl >= a) & (wl < a + 10)].mean(1) for a in edges[:-1]]))
        X = np.stack(X); assert (X > 0).all()
        S[y] = dict(X=np.log(X), raw=X, t=t[ok].reset_index(drop=True))
    return S


def z(X, stat):
    m, s = stat
    return (X - m) / (s + 1e-9)


def own(X, idx):            # per flight and band, from the plots in idx
    return X[:, idx].mean(1, keepdims=True), X[:, idx].std(1, keepdims=True)


def published(raw, idx):    # Mellor et al. scaling: scalar z per flight, then per band over the season
    f = raw[:, idx]; A = (raw - f.mean((1, 2), keepdims=True)) / f.std((1, 2), keepdims=True); B = A[:, idx]
    return (A - B.mean((0, 1), keepdims=True)) / (B.std((0, 1), keepdims=True) + 1e-9)


class Fit:
    """Ridge, alpha chosen by leaving out one training season. parts: list of (season, features flights x plots x bands, y)."""
    def __init__(s, parts):
        flat = lambda P: (np.vstack([x.reshape(-1, x.shape[-1]) for _, x, _ in P]), np.concatenate([np.tile(y, len(x)) for _, x, y in P]))
        best = (np.inf, None); seas = sorted({p[0] for p in parts})
        for a in ALPHAS:
            e = 0
            for v in seas:
                m = Ridge(a).fit(*flat([p for p in parts if p[0] != v])); X, y = flat([p for p in parts if p[0] == v]); e += mean_squared_error(y, m.predict(X))
            best = min(best, (e, a))
        s.alpha = best[1]; s.m = Ridge(s.alpha).fit(*flat(parts))
    def __call__(s, X): return s.m.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2]).mean(0)


def run(S, target, held):
    tr = [y for y in SEASONS if y != held]; T = S[held]; rate, y = T["t"].rate.values, T["t"][target].values
    Y = {q: S[q]["t"][target].values for q in tr}; al = lambda q: np.arange(len(S[q]["t"]))
    A_ = np.concatenate([S[q]["X"].reshape(-1, S[q]["X"].shape[-1]) for q in tr]); src = (A_.mean(0), A_.std(0))
    fitA = Fit([(q, z(S[q]["X"], src), Y[q]) for q in tr])
    fitB = Fit([(q, published(S[q]["raw"], al(q)), Y[q]) for q in tr])
    fitC = Fit([(q, z(S[q]["X"], own(S[q]["X"], al(q))), Y[q]) for q in tr])
    mix = lambda st: tuple((a + b) / 2 for a, b in zip(st, src))
    fitD = Fit([(q, z(S[q]["X"], mix(own(S[q]["X"], al(q)))), Y[q]) for q in tr])
    G = []
    for q in tr:
        for n in RATES:
            k = np.flatnonzero(S[q]["t"].rate.values == n); X = S[q]["X"][:, k]; G.append((q, z(X, own(X, np.arange(len(k)))), Y[q][k]))
    fitG = Fit(G); mean = np.mean(np.concatenate(list(Y.values())))
    pool = pd.concat([S[q]["t"] for q in tr]); lookup = pool.groupby("rate")[target].mean()
    err = {}
    for draw in range(DRAWS):
        rng = np.random.default_rng(draw); order = {q: {n: rng.permutation(np.flatnonzero(S[q]["t"].rate.values == n)) for n in RATES} for q in SEASONS}
        ref = lambda q, n: np.concatenate([order[q][r][: n // 3] for r in RATES])      # nested: 3 in 6 in 12 in 24
        fitE = {n: Fit([(q, z(S[q]["X"], own(S[q]["X"], ref(q, n))), Y[q]) for q in tr]) for n in (3, 6, 12, 24)}
        free = np.setdiff1d(np.arange(len(y)), ref(held, 24))                            # same scored plots for every method
        fields = {"mixed": [free], "single": [free[rate[free] == n] for n in RATES]}
        off = (y[ref(held, 12)] - fitA(z(T["X"][:, ref(held, 12)], src))).mean()
        for setting, F in fields.items():
            sq = {}
            for k in F:
                w = len(k); X = T["X"][:, k]; st = own(T["X"], k)
                P = {"mean predictor": np.full(w, mean), "fertiliser lookup": lookup[rate[k]].values,
                     "A no scaling": fitA(z(X, src)), "B published scaling": fitB(published(T["raw"], k)[:, k]),
                     "C own flight": fitC(z(X, st)), "D half-way": fitD(z(X, mix(st))), "G own flight, single-rate training": fitG(z(X, st)),
                     "F no scaling + 12 harvest labels": fitA(z(X, src)) + off}
                for n in fitE: P[f"E {n} reference plots"] = fitE[n](z(X, own(T["X"], ref(held, n))))
                for m, p in P.items(): sq.setdefault(m, []).append((p - y[k]) ** 2)
            for m, e in sq.items(): err.setdefault((m, setting), []).append(float(np.sqrt(np.mean(np.concatenate(e)))))
    return {f"{m}|{s}": v for (m, s), v in err.items()}


def published_repro():
    """Benchmark ridge (alpha 0.3) on 20 sub-plot spectra per plot, all 273 native bands, grain yield: their code's settings."""
    out = {}
    def block(ys):
        X, t = [], []
        for y in ys:
            g = pd.read_csv(W / f"info/ground_truth_selected_reindexed_{y}.csv", encoding="utf-8-sig")["GrainYield"]; g = pd.to_numeric(g, errors="coerce").values
            for d in [d for d in D if d.startswith(str(y - 2000))]:
                a = np.moveaxis(np.load(W / f"stats_by_plot_split/VNIR_{d}_mean.npy"), 0, 1).astype(np.float32)     # plots, subplots, bands
                X.append(((a - a.mean()) / a.std()).reshape(-1, a.shape[-1])); t.append(np.repeat(g, a.shape[1]))
        X, t = np.vstack(X), np.concatenate(t); X = (X - X.mean(0)) / X.std(0); k = ~np.isnan(t)
        return X[k], t[k]
    for held in SEASONS:
        Xt, yt = block([held]); nd = sum(d.startswith(str(held - 2000)) for d in D); f = lambda v: v.reshape(nd, -1, 20).mean((0, 2))
        m = Ridge(0.3).fit(*block([y for y in SEASONS if y != held])); p = m.predict(Xt)
        out[held] = float(mean_squared_error(f(yt), f(p)) ** .5); print("published ridge re-run", held, round(out[held], 2), flush=True)
    return out


if __name__ == "__main__":
    S = load(); out = {"published_ridge_yield": published_repro()}
    for target in ("N_uptake", "grain_yield"):
        R = {h: run(S, target, h) for h in SEASONS}; out[target] = R
        json.dump(out, open(RESULTS / "transfer_wheat.json", "w"), indent=1)
        print("\n" + target); print(f"{'':36s}" + "".join(f"{s+' '+str(h):>13s}" for s in ("mixed", "single") for h in SEASONS))
        for m in dict.fromkeys(k.split("|")[0] for k in R[2021]):
            print(f"{m:36s}" + "".join(f"{np.mean(R[h][f'{m}|{s}']):13.2f}" for s in ("mixed", "single") for h in SEASONS), flush=True)
