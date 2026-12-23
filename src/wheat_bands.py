"""Wavelength importance for Task B under BLOCK-held-out (deviation from the plan: under
season-held-out no spectral model beats the mean, so importance measured there means nothing)."""
from wheat import *


def main():
    X, r, wl, _ = load(); Z = snv(X, [wl < 950, wl >= 950]); (folds, inner) = splits(r)["block held out"]; out = {"region_only": [], "importance": []}
    for target in ("N_uptake", "grain_yield"):
        y = r[target].values
        for reg, (a, b) in {**REGIONS, "VNIR 420-950": (420, 950), "SWIR sensor 950-1800": (950, 1800), "all": (0, 9999)}.items():
            k = (wl >= a) & (wl < b)
            if not k.any(): continue
            p = np.zeros(len(y))
            for tr, te in folds: p[te] = PLS("reg", (1, 2, 4, 6, 8, 10, 14, 18, 24)).fit(Z[tr][:, k], y[tr], inner[tr]).predict(Z[te][:, k])
            out["region_only"].append(dict(target=target, region=reg, **score(y, p, r.year.values))); print(target, reg, round(out["region_only"][-1]["RMSE"], 2), flush=True)
    y = r.N_uptake.values
    for name in ("PLS", "boosted trees", "1D CNN"):
        for i, (tr, te) in enumerate(folds):
            kind, m = zoo("reg", 0)[name]; F = Z if kind == "snv" else X; m.fit(F[tr], y[tr], inner[tr])
            base = mean_squared_error(y[te], m.predict(F[te])) ** .5; rng = np.random.default_rng(0)
            for reg, (a, b) in REGIONS.items():
                k = (wl >= a) & (wl < b)
                if not k.any(): continue
                d = []
                for _ in range(3):
                    Q = F[te].copy(); Q[:, k] = Q[rng.permutation(len(te))][:, k]; d.append(mean_squared_error(y[te], m.predict(Q)) ** .5 - base)
                out["importance"].append(dict(model=name, region=reg, fold=i, dRMSE=float(np.mean(d))))
        print(name, {g: round(np.mean([q["dRMSE"] for q in out["importance"] if q["model"] == name and q["region"] == g]), 1) for g in REGIONS if any(q["region"] == g for q in out["importance"])}, flush=True)
    json.dump(out, open(RESULTS / "wheat_bands.json", "w"), indent=1)


if __name__ == "__main__": main()
