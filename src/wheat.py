"""Task B: nitrogen uptake and grain yield of wheat plots from UAV hyperspectral spectra."""
import json, pickle, sys, time
from common import *
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

W = DATA / "wheat" / "data"
WINDOW = (514, 630)                      # 14 May to 30 June
NCOL = {2021: "BmsNOff_CalcCombYld_kgha", 2022: "Bio N UP", 2023: "Bio N UP"}


class SafeUnpickler(pickle.Unpickler):   # downloaded pickle: allow plain containers only
    def find_class(self, *a): raise pickle.UnpicklingError("blocked")


def load():
    with open(W / "info/wavelengths.pickle", "rb") as f: wl = SafeUnpickler(f).load()
    vn = np.array(wl["VNIR"], float); sw = np.array(wl["SWIR"], float)
    edges = np.arange(420, 1801, 10.0); mid = (edges[:-1] + edges[1:]) / 2
    ok = (mid < 1340) | ((mid > 1450) & (mid < 1800))   # drop water-vapour bands, and >1960 nm (dead on 2021 dates)
    X, rows, dropped = [], [], []
    for y in (2021, 2022, 2023):
        g = pd.read_csv(W / f"info/ground_truth_selected_reindexed_{y}.csv", encoding="utf-8-sig")
        rep = g["Replicate" if y == 2021 else "rep"]
        for f in sorted((W / "stats_by_plot").glob(f"VNIR_{y-2000}*_mean.npy")):
            d = f.name.split("_")[1]; s = f.with_name(f"SWIR_{d}_mean.npy")
            if not WINDOW[0] <= int(d[2:]) <= WINDOW[1]: continue
            if not s.exists(): dropped.append((d, "no SWIR file")); continue
            v, q = np.load(f), np.load(s)
            ratio = q[:, (sw[:q.shape[1]] > 930) & (sw[:q.shape[1]] < 950)].mean() / v[:, (vn > 930) & (vn < 950)].mean()
            if not 0.7 < ratio < 1.4: dropped.append((d, f"SWIR/VNIR overlap ratio {ratio:.4f}")); continue
            # VNIR sensor up to 950 nm, SWIR sensor above; average native bands into 10 nm bins
            B = np.full((len(v), len(mid)), np.nan); sw_ = sw[:q.shape[1]]
            for j in np.flatnonzero(ok):
                src, w = (v, vn) if mid[j] < 950 else (q, sw_)
                k = (w >= edges[j]) & (w < edges[j + 1])
                if k.any(): B[:, j] = src[:, k].mean(1)
            B = B[:, ok]; bad = (np.isnan(B) | (B <= 0) | (B > 1.2)).any(1)
            if bad.any(): dropped.append((d, f"{bad.sum()} plots with dead or saturated bands"))
            X.append(B)
            rows.append(pd.DataFrame(dict(year=y, date=d, plot=g["Plot ID"], rep=rep, nrate=g["Nrate"], bad=bad,
                        N_uptake=pd.to_numeric(g[NCOL[y]], errors="coerce"), grain_yield=pd.to_numeric(g["GrainYield"], errors="coerce"))))
    X, r = np.vstack(X), pd.concat(rows, ignore_index=True)
    keep = ~r.bad & r.N_uptake.notna() & r.grain_yield.notna()
    return X[keep], r[keep].reset_index(drop=True), mid[ok], dropped


def splits(r):
    """name -> (groups for outer folds, fold iterator, groups for inner tuning)."""
    n = len(r); plot = r.groupby(["year", "plot"]).ngroup().values; block = r.groupby(["year", "rep"]).ngroup().values
    yr = r.year.values; row = np.arange(n)
    rnd = lambda g, k: [(np.flatnonzero(~np.isin(g, np.unique(g)[te])), np.flatnonzero(np.isin(g, np.unique(g)[te])))
                        for _, te in KFold(k, shuffle=True, random_state=0).split(np.unique(g))]
    return {"random row": (rnd(row, 5), row), "plot held out": (rnd(plot, 5), plot),
            "block held out": (rnd(block, 9), block), "season held out": (rnd(yr, 3), yr)}


def score(y, p, yr):
    s = {"RMSE": float(mean_squared_error(y, p) ** .5), "R2": float(r2_score(y, p))}
    for t in np.unique(yr):
        k = yr == t
        s[f"RMSE_{t}"] = float(mean_squared_error(y[k], p[k]) ** .5); s[f"bias_{t}"] = float((p[k] - y[k]).mean())
        s[f"r2corr_{t}"] = float(np.corrcoef(y[k], p[k])[0, 1] ** 2) if p[k].std() > 0 else 0.0
    return s


def main():
    X, r, wl, dropped = load()
    F = {"ref": X, "snv": snv(X, [wl < 950, wl >= 950]), "idx": indices(X, wl)[0]}
    print(X.shape, "dropped:", dropped); print(r.groupby(["year", "date"]).size().to_string())
    out = {"n": len(r), "n_plots": int(r.groupby(["year", "plot"]).ngroups), "bands": len(wl), "dropped": dropped, "scores": [], "importance": []}
    pred = {}
    for target in ("N_uptake", "grain_yield"):
        y = r[target].values; yr = r.year.values
        for sp, (folds, inner) in splits(r).items():
            p = np.zeros(len(y))
            for tr, te in folds:
                m = r.iloc[tr].groupby("nrate")[target].mean(); p[te] = r.nrate.iloc[te].map(m)
            out["scores"].append(dict(target=target, split=sp, model="fertiliser-rate lookup*", seed=0, **score(y, p, yr)))
            for name in zoo("reg"):
                for seed in range(3 if "CNN" in name else 1):
                    t0 = time.time(); p = np.zeros(len(y))
                    for tr, te in folds:
                        kind, m = zoo("reg", seed)[name]; g = inner[tr]
                        # two training seasons left: early-stop the CNN on blocks, not on a whole season
                        if "CNN" in name and sp == "season held out": g = r.groupby(["year", "rep"]).ngroup().values[tr]
                        m.fit(F[kind][tr], y[tr], g); p[te] = m.predict(F[kind][te])
                        if sp == "season held out" and seed == 0 and name in ("PLS", "1D CNN", "boosted trees"):
                            base = mean_squared_error(y[te], p[te]) ** .5; rng = np.random.default_rng(0)
                            for reg, (a, b) in REGIONS.items():
                                k = (wl >= a) & (wl < b); d = []
                                if not k.any(): continue
                                for _ in range(5):
                                    Z = F[kind][te].copy(); Z[:, k] = Z[rng.permutation(len(te))][:, k]
                                    d.append(mean_squared_error(y[te], m.predict(Z)) ** .5 - base)
                                out["importance"].append(dict(target=target, model=name, region=reg, held_out=int(yr[te][0]), dRMSE=float(np.mean(d))))
                    s = score(y, p, yr); out["scores"].append(dict(target=target, split=sp, model=name, seed=seed, **s))
                    if sp == "season held out" and seed == 0: pred[f"{target}|{name}"] = p
                    print(f"{target:12s} {sp:16s} {name:16s} s{seed} RMSE {s['RMSE']:.2f} R2 {s['R2']:.2f}  {time.time()-t0:.0f}s", flush=True)
        # one region at a time, PLS retrained, season held out
        folds, inner = splits(r)["season held out"]
        for reg, (a, b) in {**REGIONS, "VNIR 420-950": (420, 950), "SWIR sensor 950-1800": (950, 1800), "all": (0, 9999)}.items():
            k = (wl >= a) & (wl < b); p = np.zeros(len(y))
            if not k.any(): continue
            Z = F["snv"][:, k]
            for tr, te in folds: p[te] = PLS("reg", (1, 2, 4, 6, 8, 10, 14, 18, 24)).fit(Z[tr], y[tr], inner[tr]).predict(Z[te])
            out.setdefault("region_only", []).append(dict(target=target, region=reg, **score(y, p, yr)))
    json.dump(out, open(RESULTS / "wheat.json", "w"), indent=1)
    np.savez_compressed(RESULTS / "wheat_pred.npz", year=r.year, nrate=r.nrate, N_uptake=r.N_uptake, grain_yield=r.grain_yield, **pred)


if __name__ == "__main__": main()
