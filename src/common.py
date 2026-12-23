"""Shared pieces: CPU limits, spectral pre-processing, vegetation indices, models."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[v] = "3"
import copy
from pathlib import Path
import numpy as np
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(3)

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# nm. Same regions are used for both tasks, so the wavelength results can be compared.
REGIONS = {"blue 420-500": (420, 500), "green 500-600": (500, 600), "red 600-690": (600, 690),
           "red edge 690-760": (690, 760), "NIR 760-1000": (760, 1000), "NIR 1000-1350": (1000, 1350),
           "SWIR 1450-1800": (1450, 1800), "SWIR 1960-2450": (1960, 2450)}


def snv(X, blocks=None):
    """Standard normal variate per spectrum, separately per sensor block."""
    X = np.asarray(X, float); out = np.empty_like(X)
    for b in ([slice(None)] if blocks is None else blocks):
        s = X[:, b]
        out[:, b] = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
    return out


def indices(X, wl):
    """Classic indices computed from the nearest available band."""
    r = lambda nm: X[:, np.abs(wl - nm).argmin()]
    nd = lambda a, b: (r(a) - r(b)) / (r(a) + r(b) + 1e-6)
    d = {"NDVI": nd(800, 670), "GNDVI": nd(800, 550), "NDRE": nd(790, 720),
         "CIre": r(790) / (r(720) + 1e-6) - 1, "PRI": nd(531, 570), "NDWI": nd(860, 1240),
         "NDNI-like": nd(1680, 1510), "SWIR ratio": nd(1650, 2200), "WI": r(900) / (r(970) + 1e-6)}
    F = np.nan_to_num(np.column_stack(list(d.values())))
    return np.clip(F, -50, 50), list(d)


class PLS:
    """PLS regression, or PLS-DA on one-hot labels. Components picked on inner group folds."""
    def __init__(s, task, grid=(2, 4, 6, 8, 10, 14, 18, 24)): s.task, s.grid = task, grid
    def _y(s, y): return (y[:, None] == s.c).astype(float) if s.task == "cls" else y
    def _out(s, m, X):
        p = m.predict(X)
        return s.c[p.argmax(1)] if s.task == "cls" else np.ravel(p)
    def fit(s, X, y, g):
        s.c = np.unique(y)
        k = min(5, len(np.unique(g))); loss = np.zeros(len(s.grid))
        for tr, va in GroupKFold(k).split(X, y, g):
            for i, n in enumerate(s.grid):
                m = PLSRegression(min(n, X.shape[1]), scale=False).fit(X[tr], s._y(y[tr]))
                p = s._out(m, X[va])
                loss[i] += -f1_score(y[va], p, average="macro") if s.task == "cls" else mean_squared_error(y[va], p)
        s.n = s.grid[int(loss.argmin())]
        s.m = PLSRegression(min(s.n, X.shape[1]), scale=False).fit(X, s._y(y))
        return s
    def predict(s, X): return s._out(s.m, X)


def _net(n_out):
    C = torch.nn
    return C.Sequential(
        C.Conv1d(1, 16, 7, stride=2, padding=3), C.BatchNorm1d(16), C.ReLU(),
        C.Conv1d(16, 32, 5, stride=2, padding=2), C.BatchNorm1d(32), C.ReLU(),
        C.Conv1d(32, 32, 3, stride=2, padding=1), C.BatchNorm1d(32), C.ReLU(),
        C.AdaptiveAvgPool1d(8), C.Flatten(), C.Dropout(0.3), C.Linear(256, 32), C.ReLU(), C.Linear(32, n_out))


class CNN:
    """Small 1D network. Early stopping uses groups held out from the training data only."""
    def __init__(s, task, seed=0, epochs=80, patience=12): s.task, s.seed, s.epochs, s.patience = task, seed, epochs, patience
    def fit(s, X, y, g):
        torch.manual_seed(s.seed); rng = np.random.default_rng(s.seed)
        s.c = np.unique(y); s.mu, s.sd = X.mean(0), X.std(0) + 1e-6
        tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=s.seed).split(X, y, g))
        T = lambda a: torch.tensor((a - s.mu) / s.sd, dtype=torch.float32)[:, None]
        if s.task == "cls":
            t = torch.tensor(np.searchsorted(s.c, y)); n = np.bincount(t[tr].numpy(), minlength=len(s.c))
            w = torch.tensor(np.where(n > 0, len(tr) / (len(s.c) * np.maximum(n, 1)), 0), dtype=torch.float32)
            lossf = torch.nn.CrossEntropyLoss(weight=w)
        else:
            s.ym, s.ys = y.mean(), y.std(); t = torch.tensor((y - s.ym) / s.ys, dtype=torch.float32)
            lossf = lambda o, q: torch.nn.functional.mse_loss(o[:, 0], q)
        s.net = _net(len(s.c) if s.task == "cls" else 1)
        opt = torch.optim.AdamW(s.net.parameters(), lr=2e-3, weight_decay=1e-2)
        Xt, best, bad = T(X), np.inf, 0
        for _ in range(s.epochs):
            s.net.train(); p = rng.permutation(tr)
            for i in range(0, len(p) - 1, 64):
                b = p[i:i + 64]
                if len(b) < 2: continue
                opt.zero_grad(); lossf(s.net(Xt[b]), t[b]).backward(); opt.step()
            s.net.eval()
            with torch.no_grad(): l = lossf(s.net(Xt[va]), t[va]).item()
            if l < best: best, bad, keep = l, 0, copy.deepcopy(s.net.state_dict())
            else:
                bad += 1
                if bad >= s.patience: break
        s.net.load_state_dict(keep)
        return s
    def predict(s, X):
        with torch.no_grad(): o = s.net(torch.tensor((X - s.mu) / s.sd, dtype=torch.float32)[:, None]).numpy()
        return s.c[o.argmax(1)] if s.task == "cls" else o[:, 0] * s.ys + s.ym


class Sk:
    """Wrap a scikit-learn model so every model has fit(X, y, groups)."""
    def __init__(s, m): s.m = m
    def fit(s, X, y, g): s.m.fit(X, y); return s
    def predict(s, X): return s.m.predict(X)


def zoo(task, seed=0):
    """name -> (feature set, model). Hyper-parameters fixed before results."""
    hgb = dict(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed, early_stopping=False)
    if task == "cls":
        return {"majority class": ("idx", Sk(DummyClassifier())),
                "indices + logistic": ("idx", Sk(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")))),
                "PLS-DA": ("snv", PLS("cls")),
                "boosted trees": ("ref", Sk(HistGradientBoostingClassifier(class_weight="balanced", **hgb))),
                "1D CNN": ("snv", CNN("cls", seed))}
    return {"mean predictor": ("idx", Sk(DummyRegressor())),
            "indices + ridge": ("idx", Sk(make_pipeline(StandardScaler(), Ridge(1.0)))),
            "PLS": ("snv", PLS("reg")),
            "boosted trees": ("ref", Sk(HistGradientBoostingRegressor(**hgb))),
            "1D CNN": ("snv", CNN("reg", seed))}
