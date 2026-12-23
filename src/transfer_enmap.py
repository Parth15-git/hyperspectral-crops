"""Experiment 2 of docs/PREREG_transfer.md: independent check on EnMAP satellite field spectra, Czechia 2023 and 2024."""
import json
from common import *
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

CSV = DATA / "eo4ams" / "03_Plodiny2023_2024_EnMAP.csv"
EN = {"ozimé obiloviny": "winter cereals", "jarní obiloviny": "spring cereals", "kukuřice": "maize", "brambory": "potatoes", "luskoviny": "legumes",
      "trávy a pícniny": "grass and forage", "ozimá řepka (vč. řepice)": "winter rape", "jarní brukvovité plodiny": "spring brassicas",
      "řepa": "beet", "zelenina": "vegetables", "slunečnice (vč. topinamburu)": "sunflower"}
SCENES = {2023: (171, 176), 2024: (169,)}
DRAWS, NREF, CS = 20, 3, (0.001, 0.01, 0.1, 1.0)


def load():
    d = pd.read_csv(CSV, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False)
    B = [c for c in d.columns if c.startswith("BAND")]; d[B] = d[B].apply(pd.to_numeric, errors="coerce")
    d["crop"] = d.SAMAS_NAME.map(EN); d = d[d.crop.notna() & d.ID_UZ.notna()]; out = {}
    for y, days in SCENES.items():
        P = []
        for k in days:
            g = d[(d.ROK == y) & (d.DOY == k)].groupby(["ID_UZ", "crop"])[B].mean().reset_index(); g["day"] = k; P.append(g)
        out[y] = pd.concat(P, ignore_index=True)
    ok = [b for b in B if all((o[b] > 0).mean() > .99 for o in out.values())]
    n = {y: o.groupby("crop").ID_UZ.nunique() for y, o in out.items()}
    crops = sorted(c for c in EN.values() if all(n[y].get(c, 0) >= 10 for y in n))
    for y in out:
        o = out[y]; o = o[o.crop.isin(crops) & (o[ok] > 0).all(axis=1)].reset_index(drop=True)
        out[y] = dict(X=np.log(o[ok].values.astype(float)), y=o.crop.values, f=o.ID_UZ.values, day=o.day.values)
    return out, crops, len(ok)


def stats(X): return X.mean(0), X.std(0) + 1e-9


def per_scene(o, st):       # st: day -> statistics
    Z = np.empty_like(o["X"])
    for k in np.unique(o["day"]): i = o["day"] == k; Z[i] = (o["X"][i] - st[k][0]) / st[k][1]
    return Z


def model(X, y, f):
    best = (-1, None)
    for c in CS:
        s = [balanced_accuracy_score(y[va], LogisticRegression(C=c, class_weight="balanced", max_iter=500).fit(X[tr], y[tr]).predict(X[va])) for tr, va in GroupKFold(3).split(X, y, f)]
        best = max(best, (np.mean(s), c))
    return LogisticRegression(C=best[1], class_weight="balanced", max_iter=1000).fit(X, y), best


def main():
    O, crops, nb = load(); out = {"crops": crops, "bands": nb, "n": {y: {c: int((o["y"] == c).sum()) for c in crops} for y, o in O.items()}, "runs": {}}
    print(nb, "bands", out["n"], flush=True)
    for a, b in ((2023, 2024), (2024, 2023)):
        S, T = O[a], O[b]; src = stats(S["X"]); days = lambda o: np.unique(o["day"]); half = lambda st: tuple((p + q) / 2 for p, q in zip(st, src))
        XA = (S["X"] - src[0]) / src[1]; mA, cA = model(XA, S["y"], S["f"])
        st = {k: stats(S["X"][S["day"] == k]) for k in days(S)}
        mC, cC = model(per_scene(S, st), S["y"], S["f"]); mD, cD = model(per_scene(S, {k: half(v) for k, v in st.items()}), S["y"], S["f"])
        print(a, "->", b, "in-year CV balanced accuracy: A %.3f C %.3f D %.3f" % (cA[0], cC[0], cD[0]), flush=True)
        R = {"in-year CV": {"A": cA[0], "C": cC[0], "D": cD[0]}}
        def add(n, s, v): R.setdefault(f"{n}|{s}", []).append(float(v))
        def refs(o, rng):   # NREF known fields per crop and scene (fewer if a scene lacks them)
            return {k: np.concatenate([rng.permutation(np.flatnonzero((o["day"] == k) & (o["y"] == c)))[:NREF] for c in crops]) for k in days(o)}
        for draw in range(DRAWS):
            rng = np.random.default_rng(draw); rS, rT = refs(S, rng), refs(T, rng); used = np.unique(T["f"][np.concatenate(list(rT.values()))])
            free = np.flatnonzero(~np.isin(T["f"], used)); yt = T["y"][free]; bal = lambda p: balanced_accuracy_score(yt, p[free])
            mE, _ = model(per_scene(S, {k: stats(S["X"][v]) for k, v in rS.items()}), S["y"], S["f"])
            e = bal(mE.predict(per_scene(T, {k: stats(T["X"][v]) for k, v in rT.items()})))
            A = bal(mA.predict((T["X"] - src[0]) / src[1])); i = np.concatenate(list(rT.values()))
            w = np.r_[np.ones(len(XA)), np.full(len(i), len(XA) / (4 * len(i)))]          # the few new fields get 20% of the total weight
            fs = LogisticRegression(C=cA[1], class_weight="balanced", max_iter=1000).fit(np.vstack([XA, (T["X"][i] - src[0]) / src[1]]), np.r_[S["y"], T["y"][i]], sample_weight=w)
            F = bal(fs.predict((T["X"] - src[0]) / src[1]))
            for s in ("natural", "skewed"):
                add("A no scaling", s, A); add(f"E {NREF} reference fields per crop", s, e); add("F same fields added to training", s, F)
            for s, tops in (("natural", [None]), ("skewed", crops)):
                for top in tops:
                    stT = {}
                    for k in days(T):
                        c = free[T["day"][free] == k]; r = np.random.default_rng([draw, k])
                        if top is None: u = r.choice(c, min(100, len(c)), replace=False)
                        else:       # 80% one crop; drawn with replacement when that crop has too few fields
                            t, o_ = c[T["y"][c] == top], c[T["y"][c] != top]
                            if len(t) < 2: continue
                            u = np.r_[r.choice(t, 80, replace=len(t) < 80), r.choice(o_, 20, replace=len(o_) < 20)]
                        stT[k] = stats(T["X"][u])
                    if len(stT) < len(days(T)): continue
                    add("C own scene", s, bal(mC.predict(per_scene(T, stT)))); add("D half-way", s, bal(mD.predict(per_scene(T, {k: half(v) for k, v in stT.items()}))))
                    if top: add(f"C top={top}", s, bal(mC.predict(per_scene(T, stT))))
        out["runs"][f"{a}->{b}"] = R
        for k, v in R.items():
            if "|" in k: print(f"  {k:52s} {np.mean(v):.3f}  sd {np.std(v):.3f}", flush=True)
        json.dump(out, open(RESULTS / "transfer_enmap.json", "w"), indent=1)


if __name__ == "__main__": main()
