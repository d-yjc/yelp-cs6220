"""Baselines, each a star distribution P per review: class prior, user past mean, restaurant past mean and
their combination (binned past means -> smoothed star frequencies). Fit on train -> score val; refit on
train + val -> score test. Writes results/baselines.json and results/test_pred_baseline.parquet."""
import json, time
import numpy as np, pandas as pd
from common import RES, STARS, load, metrics

T0 = time.time()
COLS = ["u_mean", "u_no_hist", "r_mean", "r_no_hist"]  # raw past means (train mean if no history) + flags
BASELINES = {  # name: (label, binned past means that define the cells, description)
    "class_prior": ("Class prior", [], "star frequencies of the fit set (add-one smoothed, a < 1e-6 change), "
                                       "the same P for every review"),
    "user_mean": ("User past mean", ["u"], "star frequencies per bin of the user's past mean"),
    "restaurant_mean": ("Restaurant past mean", ["r"], "star frequencies per bin of the restaurant's past mean"),
    "combination": ("User × restaurant mean", ["u", "r"],
                    "star frequencies per cell of user-mean bin x restaurant-mean bin")}
data = {s: load(s, COLS, meta=("review_id", "stars")) for s in ("train", "val", "test")}
data["train+val"] = (pd.concat([data["train"][0], data["val"][0]], ignore_index=True),
                     np.concatenate([data["train"][1], data["val"][1]]))


def edges(X, k):
    """Interior edges of ~10 quantile bins of past mean k (rows with history). Means pile up on round
    values (e.g. 5.0), so repeated quantiles are merged and such a value gets a bin of its own."""
    x, no_hist = X[:, COLS.index(f"{k}_mean")], X[:, COLS.index(f"{k}_no_hist")]
    return np.unique(np.quantile(x[no_hist == 0], np.linspace(0.1, 0.9, 9)))


def cells(X, cuts):
    """Cell id per row (per key: bin 0 = no history, 1.. = quantile bin of the past mean) and #cells."""
    cell, n = np.zeros(len(X), np.int64), 1
    for k, e in cuts.items():
        b = np.where(X[:, COLS.index(f"{k}_no_hist")] == 1, 0,
                     1 + np.searchsorted(e, X[:, COLS.index(f"{k}_mean")], side="right"))
        cell, n = cell * (len(e) + 2) + b, n * (len(e) + 2)
    return cell, n


def predict(fit, ev, keys):
    """P for the rows of `ev`: add-one smoothed star frequencies of the `fit` rows in the same cell."""
    (fit_meta, fit_X), (_, ev_X) = fit, ev
    cuts = {k: edges(fit_X, k) for k in keys}
    cell, n = cells(fit_X, cuts)
    counts = np.bincount(cell * 5 + fit_meta.stars.to_numpy() - 1, minlength=n * 5).reshape(n, 5) + 1
    return (counts / counts.sum(1, keepdims=True))[cells(ev_X, cuts)[0]], cuts


out = {}
for name, (label, keys, how) in BASELINES.items():
    out[name] = {"label": label, "how": how + (" (~10 quantile bins of the fit set + 1 no-history bin, "
                                               "add-one smoothing)" if keys else ""), "bin_edges": {}}
    for split, fit in [("val", "train"), ("test", "train+val")]:
        P, cuts = predict(data[fit], data[split], keys)
        y = data[split][0].stars.to_numpy()
        out[name][split] = {"fit_on": fit, **metrics(y, P)}
        out[name]["bin_edges"][f"fit_on_{fit}"] = {k: np.round(e, 4).tolist() for k, e in cuts.items()}
        if name == "class_prior":  # its argmax is 5 stars for every review: store the MAE of predicting 5
            assert (P.argmax(1) == 4).all()
            out[name][split]["always_5star_mae"] = float(np.abs(5 - y).mean())
        if name == "combination" and split == "test":
            pd.DataFrame({"review_id": data[split][0].review_id,
                          **{f"p{k}": P[:, k - 1].astype(np.float32) for k in STARS}}
                         ).to_parquet(RES / "test_pred_baseline.parquet", index=False)
(RES / "baselines.json").write_text(json.dumps(out, indent=1))

print(f"{'baseline':16s} {'split':5s} {'logloss':>8s} {'acc':>7s} {'MAE':>6s}  bins (incl. no-history)")
for name, b in out.items():
    for split in ("val", "test"):
        m, e = b[split], b["bin_edges"][f"fit_on_{b[split]['fit_on']}"]
        print(f"{name:16s} {split:5s} {m['logloss']:8.4f} {m['accuracy']:7.2%} {m['mae']:6.3f} ",
              {k: len(v) + 2 for k, v in e.items()})
print(f"always 5 stars MAE: val {out['class_prior']['val']['always_5star_mae']:.3f}, "
      f"test {out['class_prior']['test']['always_5star_mae']:.3f}")
print(f"done in {time.time() - T0:.1f}s")
