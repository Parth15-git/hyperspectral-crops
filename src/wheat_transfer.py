"""EXPLORATORY (added after seeing that season-held-out models fail): does a label-free
per-flight normalisation fix transfer, and do models at least rank plots within a flight?

Per-flight normalisation: every band is z-scored over all plots of the same flight. It uses the
new flight's spectra but none of its labels. It assumes the flight covers a similar mix of plots.
"""
from wheat import *
from scipy.stats import spearmanr


def main():
    X, r, wl, _ = load(); date = r.date.values; yr = r.year.values
    base = {"ref": X, "snv": snv(X, [wl < 950, wl >= 950]), "idx": indices(X, wl)[0]}
    def per_flight(Z):
        Z = Z.copy()
        for d in np.unique(date): k = date == d; Z[k] = (Z[k] - Z[k].mean(0)) / (Z[k].std(0) + 1e-9)
        return Z
    norm = {k: per_flight(v) for k, v in base.items()}; block = r.groupby(["year", "rep"]).ngroup().values
    ndre = base["idx"][:, 2]; out = []
    def rho(y, p): return [float(spearmanr(y[date == d], p[date == d])[0]) for d in np.unique(date)]
    for target in ("N_uptake", "grain_yield"):
        y = r[target].values
        rn = rho(y, ndre)
        out.append(dict(target=target, features="raw", model="NDRE alone, untrained", rho=rn)); print(target, "NDRE alone rho %.2f" % np.mean(rn))
        rn = rho(y, r.nrate.values.astype(float))
        out.append(dict(target=target, features="-", model="fertiliser rate alone*", rho=rn)); print(target, "fertiliser rate rho %.2f" % np.mean(rn))
        for tag, F in (("raw", base), ("per-flight normalised", norm)):
            for name in list(zoo("reg"))[1:]:
                for seed in range(3 if "CNN" in name else 1):
                    p = np.zeros(len(y))
                    for t in np.unique(yr):
                        tr, te = np.flatnonzero(yr != t), np.flatnonzero(yr == t); kind, m = zoo("reg", seed)[name]
                        m.fit(F[kind][tr], y[tr], block[tr] if "CNN" in name else yr[tr]); p[te] = m.predict(F[kind][te])
                    s = dict(target=target, features=tag, model=name, seed=seed, rho=rho(y, p), **score(y, p, yr)); out.append(s)
                    print(f"{target:12s} {tag:22s} {name:16s} s{seed} RMSE {s['RMSE']:.2f} R2 {s['R2']:.2f} within-flight rho {np.mean(s['rho']):.2f} (min {min(s['rho']):.2f}) bias", *(f"{s[f'bias_{t}']:+.0f}" for t in np.unique(yr)), flush=True)
    json.dump(dict(dates=list(np.unique(date)), rows=out), open(RESULTS / "wheat_transfer.json", "w"), indent=1)


if __name__ == "__main__": main()
