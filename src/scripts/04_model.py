"""Softmax (5-class) logistic regression on the point-in-time features. Run after 03_baselines.py.
1. Numerosity reduction: learning curve over stratified (stars x year) train samples, fixed L2, alpha=1;
   n* = smallest n whose val log loss is within 0.001 of the largest sample's.
2. Coordinate search on the n* sample, scored on the full val set: alpha x penalty, then class weights,
   then minimum category-tag frequency (each step keeps the best so far).
3. Final model: the chosen settings refit on an n*-row sample of train + val. Test is read only here,
   and scored once.
Writes results/{learning_curve.csv, tuning.csv, model.json, model.pkl, val_pred.parquet, test_pred.parquet}
and report/figures/fig_{learning_curve, tuning_heatmap, fit_vs_alpha, model_vs_baselines}.pdf."""
import json, pickle, re, time
import duckdb, numpy as np, pandas as pd, matplotlib.pyplot as plt
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import FEATURES, FIG, P, RES, SEED, STARS, TEST, VAL, load, metrics, stratified_sample
from style import AXIS, BLUE, CAT, FULL, HALF, INK, INK2  # importing style applies the rcParams

T0 = time.time()
SIZES = [10_000, 25_000, 50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000]
HOLDOUT, TOL_N = 100_000, 0.001
SOLVER = dict(tol=1e-6, max_iter=1000)  # the default tol (1e-4) stops ~1e-4 of val log loss short
MIN_TAGS = [500, 2000, 5000]            # 500 = every tag column (02_features keeps tags on >= 500 restaurants)
# Memory, not CPU, limits the parallel fits (16 GB machine): an L1 fit + scoring peaks at ~8 KB per fit
# row (3.1 GB at 400K rows); 6 such workers thrashed. The workers are threads (numpy/BLAS release the GIL):
# they share X instead of memmapping copies, and loky's resource tracker no longer prints spurious tracebacks.
MEM_BUDGET, BYTES_PER_ROW = 8e9, 8e3
runtime = {}


def lap(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def fit(X, y, alpha=1.0, l1_ratio=0.0, class_weight=None):
    """StandardScaler fitted on these rows only, then the softmax regression; returned as one pipeline."""
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    if l1_ratio:  # the L1 solver (Newton steps on the explicit Hessian) fails its line search in float32
        Z = Z.astype(np.float64)
    lr = LogisticRegression(alpha=alpha, l1_ratio=l1_ratio, class_weight=class_weight,  # solvers 'auto' picks today
                            solver="newton-cd-gram" if l1_ratio else "lbfgs", **SOLVER).fit(Z, y)
    return make_pipeline(sc, lr)


def run(X, y, evals, **params):
    """Fit on (X, y); return the pipeline, fit seconds, and metrics in-sample and on each eval set."""
    t = time.time()
    m = fit(X, y, **params)
    sec = time.time() - t
    return m, sec, {"train": metrics(y, m.predict_proba(X)),
                    **{k: metrics(ye, m.predict_proba(Xe)) for k, (Xe, ye) in evals.items()}}


def row(m, sec, s):
    """One CSV row for a fit."""
    lr = m[-1]
    return {"n_features": lr.n_features_in_, "nonzero_features": int((lr.coef_ != 0).any(0).sum()),
            "train_logloss": s["train"]["logloss"], "holdout_logloss": s["holdout"]["logloss"],
            "val_logloss": s["val"]["logloss"], "val_acc": s["val"]["accuracy"], "val_mae": s["val"]["mae"],
            "n_iter": int(lr.n_iter_[0]), "seconds": round(sec, 2)}


def recent_prior(y_recent, y_fit):
    """w_k = p_recent(k) / p_fit(k): reweights the fit rows to the star mix of the fit period's last 12 months."""
    p = lambda y: np.bincount(y, minlength=6)[1:] / len(y)
    return dict(zip(STARS, (p(y_recent) / p(y_fit)).round(6).tolist()))


def entropy(y):
    """Entropy (nats) of the star mix of y = log loss of predicting y's own star frequencies for every row."""
    p = np.bincount(y, minlength=6)[1:] / len(y)
    return float(-(p * np.log(p)).sum())


tr, Xtr = load("train")
va, Xva = load("val")
ytr, yva = tr.stars.to_numpy(), va.stars.to_numpy()
star_entropy = {"train": entropy(ytr), "val": entropy(yva)}
runtime["load"] = time.time() - T0
lap(f"loaded train {Xtr.shape}, val {Xva.shape}")

# 1. Learning curve. One seed, so the samples nest; the holdout is drawn outside the largest one.
t = time.time()
rows = {n: stratified_sample(tr, n).index.to_numpy() for n in SIZES}
outside = np.setdiff1d(np.arange(len(tr)), rows[SIZES[-1]])
hold = np.sort(np.random.default_rng(SEED).choice(outside, HOLDOUT, replace=False))
evals = {"holdout": (Xtr[hold], ytr[hold]), "val": (Xva, yva)}
fits = Parallel(n_jobs=2, prefer="threads")(delayed(run)(Xtr[r], ytr[r], evals) for r in rows.values())
lc = pd.DataFrame([{"n": n, **row(*f)} for n, f in zip(SIZES, fits)])
n_star = int(lc.n[lc.val_logloss <= lc.val_logloss.iloc[-1] + TOL_N].min())
lc.to_csv(RES / "learning_curve.csv", index=False)
runtime["learning_curve"] = time.time() - t
lap(f"learning curve (L2, alpha=1):\n{lc.to_string(index=False)}\nn* = {n_star:,}")

# Both n*-row fit samples are drawn now so that the 2 GB train matrix can be freed before tuning:
# the train sample (tuning) and the train + val sample (final model; train rows come first in tv).
Xf, yf = Xtr[rows[n_star]], ytr[rows[n_star]]
tv = pd.concat([tr, va], ignore_index=True)
ftv = stratified_sample(tv, n_star).index.to_numpy()
Xtv_s = np.concatenate([Xtr[ftv[ftv < len(tr)]], Xva[ftv[ftv >= len(tr)] - len(tr)]])
ytv_s = tv.stars.to_numpy()[ftv]
del Xtr, fits

# 2. Coordinate search on the n* sample, scored on the full val set.
t = time.time()
par = Parallel(n_jobs=int(np.clip(MEM_BUDGET // (BYTES_PER_ROW * n_star), 1, 6)), prefer="threads")
last12 = (tr.date >= pd.Timestamp(VAL) - pd.DateOffset(years=1)).to_numpy()  # 2018-09-15 .. 2019-09-14
WEIGHTS = {"none": None, "balanced": "balanced", "recent_prior": recent_prior(ytr[last12], yf)}
TAGS = [c for c in FEATURES if c.startswith("r_tag_")]
# Restaurants per tag column, counted in business.parquet with 02_features' category parsing and slugs
# (static restaurant data: no reviews, no labels, no test rows).
slug = lambda t: re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
tag_n = {f"r_tag_{slug(t)}": n for t, n in duckdb.execute(f"""SELECT t, count(*) FROM (SELECT unnest(list_filter(
  list_distinct(list_transform(string_split(replace(replace(categories, 'Beer, Wine', 'Beer & Wine'),
  'Books, Mags, Music', 'Books & Mags & Music'), ','), lambda x: trim(x))), lambda x: x <> 'Restaurants')) t
  FROM '{P}/business.parquet') GROUP BY t HAVING count(*) >= {MIN_TAGS[0]}""").fetchall()}
assert set(tag_n) == set(TAGS), set(tag_n) ^ set(TAGS)  # the same 73 tag columns 02 built
keep = lambda m: [j for j, c in enumerate(FEATURES) if tag_n.get(c, m) >= m]  # column indices at min tag m
CFG = ["alpha", "l1_ratio", "class_weight", "min_tag"]
log, models = [], []


def tune(step, cfgs):
    """Fit the configs on the n* sample in parallel and log them; return the index of the lowest val log
    loss so far (the previous step's best is each step's implicit baseline candidate)."""
    sets = {}
    for m in {c["min_tag"] for c in cfgs}:
        j = keep(m)
        sets[m] = Xf[:, j], yf, {k: (X[:, j], y) for k, (X, y) in evals.items()}
    fits = par(delayed(run)(*sets[c["min_tag"]], alpha=c["alpha"], l1_ratio=c["l1_ratio"],
                            class_weight=WEIGHTS[c["class_weight"]]) for c in cfgs)
    for c, f in zip(cfgs, fits):
        log.append({"step": step, **c, **row(*f)})
        models.append(f[0])
    best = int(np.argmin([r["val_logloss"] for r in log]))
    lap(f"step {step}: {len(cfgs)} fits, {par.n_jobs} workers; best so far "
        + ", ".join(f"{k}={log[best][k]}" for k in CFG)
        + f", val log loss {log[best]['val_logloss']:.5f}")
    return best


cfg = lambda i: {k: log[i][k] for k in CFG}
alphas = (10.0 ** np.arange(-2, np.ceil(np.log10(n_star)) + 1)).tolist()  # strong ~ n*: penalty vs summed loss
ia = tune("a_alpha_penalty", [dict(alpha=a, l1_ratio=l1, class_weight="none", min_tag=MIN_TAGS[0])
                              for l1 in (0.0, 1.0) for a in alphas])
ib = tune("b_class_weight", [{**cfg(ia), "class_weight": w} for w in ("balanced", "recent_prior")])
ic = tune("c_min_tag", [{**cfg(ib), "min_tag": m} for m in MIN_TAGS[1:]])
best, tuned = cfg(ic), models[ic]
tune_df = pd.DataFrame(log)
tune_df.to_csv(RES / "tuning.csv", index=False)
runtime["tuning"] = time.time() - t
print(tune_df.drop(columns=["val_acc"]).to_string(index=False))

# 3. Final model on the n*-row sample of train + val (scaler refit, recent prior from its last 12 months).
t = time.time()
cols = keep(best["min_tag"])
Xs, ys = Xtv_s[:, cols], ytv_s
last12_tv = (tv.date >= pd.Timestamp(TEST) - pd.DateOffset(years=1)).to_numpy()  # 2019-11-14 .. 2020-11-13
final_w = {**WEIGHTS, "recent_prior": recent_prior(tv.stars.to_numpy()[last12_tv], ys)}[best["class_weight"]]
final = fit(Xs, ys, alpha=best["alpha"], l1_ratio=best["l1_ratio"], class_weight=final_w)
runtime["final_fit"] = time.time() - t
base = json.loads((RES / "baselines.json").read_text())


def versus(split, m):
    """Model minus each baseline (negative = model better) and whether it beats all of them."""
    d = {k: {"logloss": m["logloss"] - b[split]["logloss"], "mae": m["mae"] - b[split]["mae"]} for k, b in base.items()}
    d["always_5star"] = {"mae": m["mae"] - base["class_prior"][split]["always_5star_mae"]}
    return {k: all(v[k] < 0 for v in d.values() if k in v) for k in ("logloss", "mae")}, d


# The val verdict is computed and printed before test is read (not asserted: a loss would be a finding).
P_val = tuned.predict_proba(Xva[:, cols])
val_m = metrics(yva, P_val)
beat_val, diff_val = versus("val", val_m)
lap(f"beats_all_baselines_val: {beat_val} (tuned train-only model on val; test not read yet)")
te, Xte = load("test")  # the only read of the test split
P_test = final.predict_proba(Xte[:, cols])
test_m = metrics(te.stars.to_numpy(), P_test)
beat_test, diff_test = versus("test", test_m)
for name, meta, Pr in [("val_pred", va, P_val), ("test_pred", te, P_test)]:
    probs = {f"p{k}": Pr[:, k - 1].astype(np.float32) for k in STARS}
    pd.DataFrame({"review_id": meta.review_id, "stars": meta.stars, **probs}).to_parquet(RES / f"{name}.parquet",
                                                                                         index=False)
features = [FEATURES[j] for j in cols]
with open(RES / "model.pkl", "wb") as fh:
    pickle.dump({"features": features, "final": final, "tuned_train_only": tuned}, fh)
runtime["total"] = time.time() - T0
step_a = tune_df[tune_df.step == "a_alpha_penalty"]
step_b = [log[ia]] + [r for r in log if r["step"] == "b_class_weight"]  # with the previous best as baseline
step_c = [log[ib]] + [r for r in log if r["step"] == "c_min_tag"]
out = {
    "notes": {
        "n_star": f"smallest learning-curve n whose val log loss is <= that of n={SIZES[-1]:,} plus {TOL_N} "
                  "(L2, alpha=1, no class weights)",
        "samples": "proportional stratified (stars x year) samples, common.stratified_sample(df, n, seed=0); "
                   "train samples of one seed nest; the n* train sample is stratified_sample(train, n_star)",
        "holdout": f"{HOLDOUT:,} random train rows outside the largest learning-curve sample, never fitted",
        "tuned_train_only": "chosen settings fit on the n* train sample, scored on the full val set",
        "final": "chosen settings refit on an n*-row sample of train + val (scaler refit), scored once on test",
        "alpha": "sklearn LogisticRegression alpha (= 1/C); the penalty is added to the loss summed over rows",
        "refits": "L2 fits use float32 X (lbfgs); L1 fits cast X to float64 (newton-cd-gram fails its line "
                  "search in float32 at large n); sklearn.base.clone(tuned_train_only) copies the settings",
        "metrics": "log loss in nats; accuracy of argmax; MAE of the median star of P; recall per true star; "
                   "confusion rows = true stars 1..5, columns = predicted",
        "diff": "model minus baseline: negative = model better",
        "star_entropy": "entropy (nats) of each split's star mix = log loss of predicting that split's own star "
                        "frequencies for every review; val's mix is more extreme than train's, which is most of why "
                        "val log loss sits below train's at every n (test: describe.json "
                        "test_freq_entropy_lower_bound)",
        "model_pkl": "dict: features (column order of X), final and tuned_train_only = "
                     "sklearn Pipeline(StandardScaler, LogisticRegression); use .predict_proba(X)",
    },
    "n_star": n_star,
    "learning_curve": {"train_rows": len(tr), "n_star_share_of_train": n_star / len(tr),  # rows as in the CSV
                       "at_n_star": lc[lc.n == n_star].iloc[0].to_dict(), "at_largest_n": lc.iloc[-1].to_dict()},
    "star_entropy": star_entropy,
    "hyperparameters": {**best, "penalty": "L1" if best["l1_ratio"] else "L2", "solver": final[-1].solver_,
                        **SOLVER},
    "class_weight_values": {"tuned_train_only": WEIGHTS[best["class_weight"]], "final": final_w},
    "tuning_choices_val_logloss": {
        "alpha_penalty_best": {("L1" if l1 else "L2"): {"alpha": float(g.alpha.loc[g.val_logloss.idxmin()]),
                                                        "val_logloss": float(g.val_logloss.min())}
                               for l1, g in step_a.groupby("l1_ratio")},
        "class_weight": {r["class_weight"]: r["val_logloss"] for r in step_b},
        "min_tag": {str(r["min_tag"]): {"n_features": r["n_features"], "val_logloss": r["val_logloss"]}
                    for r in step_c}},
    "n_features_in": len(FEATURES), "n_features_used": len(cols),
    "n_features_nonzero_final": int((final[-1].coef_ != 0).any(0).sum()), "features_used": features,
    "tuned_train_only": {"fit_rows": n_star, "train_in_sample": metrics(yf, tuned.predict_proba(Xf[:, cols])),
                         "val": val_m},
    "final": {"fit_rows": n_star, "in_sample": metrics(ys, final.predict_proba(Xs)), "test": test_m},
    "beats_all_baselines_val": beat_val, "vs_baselines_val": diff_val,
    "beats_all_baselines_test": beat_test, "vs_baselines_test": diff_test,
    "runtime_seconds": {k: round(v, 1) for k, v in runtime.items()},
}
(RES / "model.json").write_text(json.dumps(out, indent=1))
lap(f"chosen: {best}; features used {len(cols)}, nonzero {out['n_features_nonzero_final']}")
print("beats_all_baselines_val:", beat_val, "| beats_all_baselines_test:", beat_test)
print(f"{'':24s} {'logloss':>8s} {'acc':>7s} {'MAE':>6s}")
for name, m in [*((f"{k} (test)", b["test"]) for k, b in base.items()), ("model, tuned (val)", val_m),
                ("model, final (test)", test_m)]:
    print(f"{name:24s} {m['logloss']:8.4f} {m['accuracy']:7.2%} {m['mae']:6.3f}")

# Figures ---------------------------------------------------------------------------------------------
K = lambda v: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}K" if v >= 1e3 else f"{v:g}"  # 25000 -> 25K
LINES = [("train_logloss", "Train rows, in-sample", CAT[1], (0, (3, 1.6))),  # dashed, drawn on top
         ("holdout_logloss", "Train rows, held out", CAT[2], "-"), ("val_logloss", "Validation set", CAT[0], "-")]
REF = dict(color=INK2, lw=1.1, ls=(0, (4, 2.7)))  # reference lines
DOT = dict(marker="o", ms=4.5, mec="white", mew=1)


def gap(ax, x, y0, y1, text, ha, **kw):
    """Two-headed arrow between two curves at x, named beside it."""
    ax.annotate("", (x, y0), (x, y1), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8, shrinkA=4, shrinkB=4))
    ax.annotate(text, (x, (y0 + y1) / 2), xytext=(5 if ha == "left" else -5, 0), textcoords="offset points",
                ha=ha, va="center", color=INK2, **kw)


# Learning curve: overview of the three losses, and a zoom on val with the n* tolerance band
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4))
for col, label, color, ls in LINES:
    a1.plot(lc.n, lc[col], ls=ls, color=color, label=label, zorder=3 if ls != "-" else 2, **DOT)
first, last = lc.iloc[0], lc.iloc[-1]
gap(a1, first.n * 1.12, first.train_logloss, first.holdout_logloss, "overfitting", "left")
gap(a1, last.n / 1.12, last.val_logloss, last.holdout_logloss,  # white box: the n* line passes behind it
    "later period:\nlower loss\n(more 1- and\n5-star reviews)", "right", bbox=dict(fc="white", ec="none", pad=1))
a1.legend(loc="center left", bbox_to_anchor=(0, 0.42))
a1.set(ylabel="Log loss", title="Log loss vs fit-sample size (L2, α = 1)")
ref, z = lc.val_logloss.iloc[-1], lc[lc.n >= 50_000]  # zoom: without 10K/25K the 0.001 band is visible
a2.axhspan(ref, ref + TOL_N, color=CAT[0], alpha=0.12, lw=0)
a2.plot(z.n, z.val_logloss, color=CAT[0], **DOT)
a2.annotate(f"within {TOL_N} of n = {K(SIZES[-1])}", (z.n.iloc[0], ref + TOL_N / 2), va="center", color=INK2)
a2.set(ylabel="Validation log loss", title="Validation only, n ≥ 50K (zoom)")
for ax, n in [(a1, lc.n), (a2, z.n)]:
    ax.axvline(n_star, **REF)
    ax.annotate(f"n* = {K(n_star)}", (n_star, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", ha="left", va="top", color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(n, [K(v) for v in n])
    ax.minorticks_off()
    ax.set_xlabel("Rows in the stratified train sample (log scale)")
fig.savefig(FIG / "fig_learning_curve.pdf")

# Tuning heatmap: alpha x penalty, val log loss, best cell outlined
grid = step_a.pivot(index="l1_ratio", columns="alpha", values="val_logloss")
norm = Normalize(grid.min().min(), grid.max().max())
fig, ax = plt.subplots(figsize=(FULL, 1.35))
ax.pcolormesh(grid.to_numpy(), cmap=LinearSegmentedColormap.from_list("blue", BLUE), norm=norm,
              edgecolors="white", linewidth=2)
bi, bj = list(grid.index).index(best["l1_ratio"]), list(grid.columns).index(best["alpha"])
for (i, j), v in np.ndenumerate(grid.to_numpy()):
    ax.text(j + 0.5, i + 0.5, f"{v:.4f}", ha="center", va="center", color="white" if norm(v) > 0.5 else INK,
            fontweight="bold" if (i, j) == (bi, bj) else "normal")
ax.add_patch(Rectangle((bj + 0.04, bi + 0.06), 0.92, 0.88, fill=False, ec=INK, lw=1.4))
ax.set_xticks(np.arange(len(grid.columns)) + 0.5, [K(a) for a in grid.columns])
ax.set_yticks([0.5, 1.5], ["L2" if not l1 else "L1" for l1 in grid.index])
ax.tick_params(length=0)
ax.grid(False), ax.spines.bottom.set_visible(False)
ax.set(xlabel=f"α (no class weights): weight of the penalty against the training loss summed over "
              f"n* = {K(n_star)} rows",
       title="Validation log loss by penalty and α (outlined: lowest; cells that print equal differ by "
             "< 0.0001)")
fig.savefig(FIG / "fig_tuning_heatmap.pdf")

# Fit vs alpha for the chosen penalty: in-sample vs held-out vs val
ch = step_a[step_a.l1_ratio == best["l1_ratio"]].sort_values("alpha")
fig, ax = plt.subplots(figsize=(HALF, 2.4))
for col, label, color, ls in LINES:
    ax.plot(ch.alpha, ch[col], ls=ls, color=color, label=label, zorder=3 if ls != "-" else 2, **DOT)
ax.annotate("underfitting", (ch.alpha.iloc[-2], ch.val_logloss.iloc[-2]), xytext=(-6, 0),
            textcoords="offset points", ha="right", va="center", color=INK2)
ax.axvline(best["alpha"], **REF)
ax.annotate(f"chosen α = {K(best['alpha'])}", (best["alpha"], 1), xycoords=("data", "axes fraction"),
            xytext=(4, -2), textcoords="offset points", ha="left", va="top", color=INK2)
ax.set_xscale("log")
ax.set_xticks(ch.alpha, [K(a) for a in ch.alpha])
ax.minorticks_off()
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
ax.set(xlabel="α (log scale)", ylabel="Log loss",
       title=f"{'L1' if best['l1_ratio'] else 'L2'}, n* = {K(n_star)} rows, no class weights")
fig.savefig(FIG / "fig_fit_vs_alpha.pdf")

# Model vs baselines on test: two panels (log loss, MAE), model highlighted, every bar labelled.
# "Always 5 stars" (the proposal's baseline) is a point guess: it has an MAE but no log loss. The class prior's
# MAE comes from its median star (train + val mix, as fitted for test), which its label names.
prior_median = int(np.searchsorted(np.cumsum(np.bincount(tv.stars.to_numpy(), minlength=6)[1:]) / len(tv), 0.5)) + 1
labels = ["Always 5 stars", *(b["label"] + (f" (median {prior_median} stars)" if k == "class_prior" else "")
                              for k, b in base.items()), "Softmax regression"]
y = np.arange(len(labels))[::-1]
fig, axs = plt.subplots(1, 2, figsize=(FULL, 1.95), sharey=True)
for ax, key, title in [(axs[0], "logloss", "Test log loss (lower is better)"),
                       (axs[1], "mae", "Test MAE in stars (lower is better)")]:
    v = [base["class_prior"]["test"]["always_5star_mae"] if key == "mae" else np.nan,
         *(b["test"][key] for b in base.values()), test_m[key]]
    bars = ax.barh(y, v, 0.55, color=[AXIS] * (len(labels) - 1) + [CAT[0]])
    ax.bar_label(bars, ["" if np.isnan(x) else f"{x:.3f}" for x in v], padding=3, color=INK)
    ax.set(title=title, xlim=(0, np.nanmax(v) * 1.22))
    ax.xaxis.set_visible(False), ax.grid(False)
    ax.spines.left.set_visible(True), ax.spines.bottom.set_visible(False)
axs[0].annotate("n/a (point prediction, no probabilities)", (0, y[0]), xytext=(4, 0), textcoords="offset points",
                va="center", color=INK2)
axs[0].set_yticks(y, labels)
fig.savefig(FIG / "fig_model_vs_baselines.pdf")
lap("figures written")
