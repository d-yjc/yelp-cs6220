"""Shared by 03-07: paths, split dates, feature loading, metrics and stratified sampling."""
import json, pathlib
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, log_loss

ROOT = pathlib.Path(__file__).resolve().parents[2]
P, RES, FIG = ROOT / "data/parquet", ROOT / "results", ROOT / "report/figures"
VAL, TEST = "2019-09-15", "2020-11-14"  # first day of val / test; train is everything before VAL
STARS = [1, 2, 3, 4, 5]
SEED = 0
GROUPS = json.loads((RES / "feature_groups.json").read_text())  # {"user": [...], "restaurant": [...], ...}
FEATURES = [c for cols in GROUPS.values() for c in cols]        # all model inputs, in group order


def load(split, cols=FEATURES, meta=("review_id", "date", "stars")):
    """One split in file order: (frame of the `meta` columns, C-ordered float32 array of `cols`)."""
    df = pd.read_parquet(P / f"features_{split}.parquet", columns=[*meta, *cols])
    X = np.empty((len(df), len(cols)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = df[c].to_numpy()
    return df[list(meta)].reset_index(drop=True), X


def metrics(y, P):
    """Scores of class probabilities P (n x 5; columns = stars 1..5) against true stars y."""
    P = np.asarray(P, np.float64)
    P = P / P.sum(1, keepdims=True)  # float32 rows can miss 1 by ~1e-7; log_loss warns at 1.5e-8
    y = np.asarray(y)
    pred = P.argmax(1) + 1
    median = (np.cumsum(P, 1) < 0.5).sum(1) + 1  # smallest k with P(stars <= k) >= 0.5: optimal for |error|
    cm = confusion_matrix(y, pred, labels=STARS)  # rows = true stars, columns = predicted (argmax)
    n_true = cm.sum(1)
    return {"n": len(y), "logloss": float(log_loss(y, P, labels=STARS)), "accuracy": float((pred == y).mean()),
            "mae": float(np.abs(median - y).mean()),
            "recall": {str(k): float(cm[i, i] / n_true[i]) if n_true[i] else None for i, k in enumerate(STARS)},
            "confusion": cm.tolist()}


def stratified_sample(df, n, seed=SEED):
    """n rows of df in proportion to its (stars x year) strata. Each row gets a random percentile rank
    within its stratum and the n lowest ranks are kept, so every stratum fills at the same rate and,
    for one seed, smaller samples nest inside larger ones. Returns the sampled rows of df."""
    u = np.random.default_rng(seed).random(len(df))
    pct = pd.Series(u).groupby([df.stars.to_numpy(), df.date.dt.year.to_numpy()]).rank(pct=True).to_numpy()
    return df.iloc[np.sort(np.lexsort((u, pct))[:n])]
