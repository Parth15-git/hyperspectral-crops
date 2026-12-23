"""Task A: crop mapping from PRISMA satellite spectra (HyDACI6, Brasov 2024)."""
import csv, io, json, sys, time, zipfile
from common import *
import scipy.io
from scipy import ndimage as nd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

ZIP = DATA / "hydaci6" / "hydaci6.zip"
NAMES = {1: "winter wheat", 2: "spring wheat", 3: "corn", 9: "sugar beet", 12: "perm. grassland", 16: "rapeseed"}
PRIMARY = "20240514"
DATES = ("20240323", "20240514", "20240618", "20240630", "20240711", "20241018")
BUFFER = 3       # pixels


def member(z, end):
    return next(n for n in z.namelist() if n.endswith(end))


def labels():
    with zipfile.ZipFile(ZIP) as z:
        L = scipy.io.loadmat(io.BytesIO(z.read(member(z, "Labels_mask_2024.mat"))))["mask"]
        t = z.read(member(z, "Spectral_bands.csv")).decode("utf-8-sig")
    wl = np.array([float(r[0]) for r in csv.reader(io.StringIO(t)) if r])
    F = np.zeros(L.shape, int); n = 0                      # field id = connected patch of one label
    for c in NAMES:
        cc, k = nd.label(L == c)
        size = np.bincount(cc.ravel())
        for i in range(1, k + 1):
            if size[i] >= 10: n += 1; F[cc == i] = n
    return L, F, wl


def cube(date):
    """One scene. Values are kept only for the caller's crop, so memory stays under 1 GB."""
    with zipfile.ZipFile(ZIP) as z, z.open(member(z, f"{date}.mat")) as f:
        d = scipy.io.loadmat(f)
    return next(v for k, v in d.items() if not k.startswith("__"))


def cleanup(X, wl):
    """Drop water-vapour regions and any band that is empty in more than 1% of samples."""
    ok = ((wl >= 420) & (wl < 1340)) | ((wl > 1450) & (wl < 1800)) | ((wl > 1960) & (wl < 2450))
    ok &= (X <= 0).mean(0) < 0.01
    ok &= wl > np.r_[-np.inf, np.maximum.accumulate(wl)[:-1]]   # VNIR/SWIR overlap: no band twice
    return ok


def field_acc(y, p, f):
    return float(np.mean([np.bincount(p[f == i]).argmax() == y[f == i][0] for i in np.unique(f)]))


def folds(kind, y, f, rc, seed):
    if kind == "random pixel":
        return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(y, y))
    out = []
    # Deal each crop's fields out at random. (StratifiedGroupKFold returns the same folds for every seed here.)
    rng = np.random.default_rng(seed); fold_of = {}
    for c in np.unique(y):
        ids = rng.permutation(np.unique(f[y == c])); o = rng.integers(3)
        for i, q in enumerate(ids): fold_of[q] = (i + o) % 3
    k = np.array([fold_of[q] for q in f])
    for i in range(3):
        tr, te = np.flatnonzero(k != i), np.flatnonzero(k == i)
        m = np.zeros((700, 700), bool); m[rc[te, 0], rc[te, 1]] = True
        near = nd.distance_transform_cdt(~m, "chessboard") <= BUFFER
        out.append((tr[~near[rc[tr, 0], rc[tr, 1]]], te))
    return out


def evaluate(F, y, f, rc, wl, models, kinds, seeds, importance=None):
    rows = []
    for kind in kinds:
        for name in models:
            for seed in seeds:
                t0 = time.time(); p = np.zeros(len(y), int)
                for tr, te in folds(kind, y, f, rc, seed):
                    fs, m = zoo("cls", seed)[name]
                    g = f[tr] if kind != "random pixel" else np.arange(len(tr))
                    m.fit(F[fs][tr], y[tr], g); p[te] = m.predict(F[fs][te])
                    if importance is not None and kind != "random pixel" and name in ("PLS-DA", "boosted trees", "1D CNN"):
                        base = f1_score(y[te], p[te], average="macro"); rng = np.random.default_rng(seed)
                        for reg, (a, b) in REGIONS.items():
                            k = (wl >= a) & (wl < b)
                            if not k.any(): continue
                            Z = F[fs][te].copy(); Z[:, k] = Z[rng.permutation(len(te))][:, k]
                            importance.append(dict(model=name, region=reg, seed=seed, dF1=float(base - f1_score(y[te], m.predict(Z), average="macro"))))
                rows.append(dict(split=kind, model=name, seed=seed, F1=float(f1_score(y, p, average="macro")),
                                 acc=float(accuracy_score(y, p)), field_acc=field_acc(y, p, f),
                                 cm=confusion_matrix(y, p, labels=list(NAMES)).tolist()))
                print(f"{kind:15s} {name:20s} s{seed} F1 {rows[-1]['F1']:.3f} acc {rows[-1]['acc']:.3f} field {rows[-1]['field_acc']:.2f} {time.time()-t0:.0f}s", flush=True)
    return rows


def main():
    L, Fm, wl = labels(); r, c = np.nonzero(Fm); rc = np.column_stack([r, c]); y = L[r, c].astype(int); f = Fm[r, c]
    cache = DATA / "hydaci6" / "labelled_pixels.npz"
    if not cache.exists():
        S = {}
        for d in DATES:
            q = cube(d); print(d, q.shape, q.dtype, flush=True); S[d] = q[r, c].astype(np.float32)
            del q
        np.savez(cache, **S)
    S = np.load(cache)
    out = {"n": len(y), "classes": {NAMES[k]: dict(pixels=int((y == k).sum()), fields=len(np.unique(f[y == k]))) for k in NAMES}, "dates": {}}
    print(out)

    def feats(X, w): return {"ref": X, "snv": snv(X), "idx": indices(X, w)[0]}
    X = S[PRIMARY].astype(float); ok = cleanup(X, wl); w = wl[ok]; F = feats(X[:, ok], w)
    out["bands_kept"], out["value_range"] = int(ok.sum()), [float(X[:, ok].min()), float(X[:, ok].max())]
    imp = []; names = list(zoo("cls"))
    out["scores"] = evaluate(F, y, f, rc, w, names, ("random pixel", "field held out"), range(5), imp); out["importance"] = imp
    out["region_only"] = []
    for reg, (a, b) in {**REGIONS, "VNIR 420-1000": (420, 1000), "SWIR 1000-2450": (1000, 2450), "all": (0, 9999)}.items():
        k = (w >= a) & (w < b)
        if not k.any(): continue
        s = []
        for seed in range(5):
            p = np.zeros(len(y), int)
            for tr, te in folds("field held out", y, f, rc, seed):
                p[te] = PLS("cls", (1, 2, 3, 4, 6, 8, 10, 14, 18, 24)).fit(F["snv"][tr][:, k], y[tr], f[tr]).predict(F["snv"][te][:, k])
            s.append(float(f1_score(y, p, average="macro")))
        out["region_only"].append(dict(region=reg, F1=s))
    # secondary, exploratory: other dates and all dates stacked
    A = []
    for d in DATES:
        Z = S[d].astype(float); o = cleanup(Z, wl); G = feats(Z[:, o], wl[o]); A.append(G)
        print("==", d); out["dates"][d] = evaluate(G, y, f, rc, wl[o], ["PLS-DA", "boosted trees"], ("field held out",), range(3))
    print("== all dates"); G = {k: np.hstack([a[k] for a in A]) for k in ("ref", "snv", "idx")}
    out["dates"]["all six"] = evaluate(G, y, f, rc, wl, ["PLS-DA", "boosted trees"], ("field held out",), range(3))
    assert len({tuple(k) for k in [np.concatenate([te for _, te in folds('field held out', y, f, rc, q)]).tolist() for q in range(5)]}) == 5
    json.dump(out, open(RESULTS / "satellite.json", "w"), indent=1)


if __name__ == "__main__": main()
