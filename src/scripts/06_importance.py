"""What each feature group adds (run after 04_model.py). All scores are on the val split.
1. Feature-group ablation: the tuned model's settings (alpha, penalty, class weights) refit on the same
   n* train sample with only some groups of results/feature_groups.json; "all" = the tuned model.
2. Grouped permutation importance of the tuned train-only model on a fixed random 100K-row val subset:
   correlated columns are permuted together (one row permutation per group; asserted: no pair of columns
   in different groups has |r| > 0.8 on the subset), 5 repeats.
3. Coefficient check of the final model: class-5 minus class-1 coefficient of key standardized features,
   and the joint effect of the collinear user rating-history block (swapped in from each u_mean decile).
Writes results/{ablation.json, importance.csv, coefficients.json, importance_summary.json} and
report/figures/fig_{ablation, importance}.pdf."""
import json, pickle, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import clone
from common import FIG, GROUPS, P, RES, SEED, STARS, load, metrics, stratified_sample
from style import AXIS, CAT, HALF, INK, INK2  # importing style applies the rcParams

T0 = time.time()
PERM_ROWS, REPEATS, SWAP_ROWS = 100_000, 5, 20_000
MAX_CROSS_R = 0.8  # columns correlated above this (|r|) must share a permutation group
TOL_N = 0.001      # = TOL_N in 04_model.py: val log losses within 0.001 count as equivalent (choice of n*)
pkl = pickle.loads((RES / "model.pkl").read_bytes())
FEATS, tuned, final = pkl["features"], pkl["tuned_train_only"], pkl["final"]  # FEATS = column order of X
mj = json.loads((RES / "model.json").read_text())
base = json.loads((RES / "baselines.json").read_text())
col = {c: j for j, c in enumerate(FEATS)}


def lap(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def take_rows(split, idxs, cols):
    """For each index array in idxs, those rows (file order) of a features file as a float32 array. The columns
    are read whole into one Arrow table (~2 GB for train); only the taken rows are converted to numpy."""
    t = pq.read_table(P / f"features_{split}.parquet", columns=cols)
    return [np.column_stack([s.column(c).to_numpy() for c in cols]).astype(np.float32) for s in map(t.take, idxs)]


def row_loss(y, Pr):
    """Per-review log loss, rows renormalized as in common.metrics."""
    Pr = np.asarray(Pr, np.float64)
    return -np.log((Pr / Pr.sum(1, keepdims=True))[np.arange(len(y)), y - 1])


tr, _ = load("train", cols=[], meta=("date", "stars"))  # what stratified_sample needs
fit_idx = stratified_sample(tr, mj["n_star"]).index.to_numpy()  # the tuned model's fit sample (04_model.py)
fit1_idx = stratified_sample(tr, mj["n_star"], seed=SEED + 1).index.to_numpy()  # another sample, same recipe
Xf, Xf1 = take_rows("train", [fit_idx, fit1_idx], FEATS)
yf, yf1 = tr.stars.to_numpy()[fit_idx], tr.stars.to_numpy()[fit1_idx]
del tr
va, Xva = load("val", cols=FEATS, meta=("user_id", "business_id", "stars"))
yva, users, biz = va.stars.to_numpy(), va.user_id.to_numpy(), va.business_id.to_numpy()
lap(f"n* train samples {Xf.shape} (seed {SEED}) and {Xf1.shape} (seed {SEED + 1}), val {Xva.shape}")

# 1. Ablation ------------------------------------------------------------------------------------------
ABL = {"user": ("User only", ["user"]), "restaurant": ("Restaurant only", ["restaurant"]),
       "user_restaurant": ("User + restaurant", ["user", "restaurant"]),
       "all": ("User + restaurant + user × restaurant (tuned model)", ["user", "restaurant", "user_x_restaurant"])}
abl_cols = {k: [col[c] for g in gs for c in GROUPS[g] if c in col] for k, (_, gs) in ABL.items()}


def fit_score(X, y, j):
    m = clone(tuned).fit(X[:, j], y)  # same alpha, penalty, class weights, solver and tol as the tuned model
    return m[-1].n_iter_[0], m.predict_proba(Xva[:, j])


SEED1 = ["user_restaurant", "all"]  # refit on the seed-1 sample too: how much the u x r gain depends on the sample
jobs = [(Xf, yf, abl_cols[k]) for k in ABL] + [(Xf1, yf1, abl_cols[k]) for k in SEED1]
out = Parallel(n_jobs=2, prefer="threads")(delayed(fit_score)(*a) for a in jobs)  # threads share Xva (as in 04)
fits = dict(zip(ABL, out))
abl_m = {k: {**metrics(yva, Pr), "n_iter": int(it)} for k, (it, Pr) in fits.items()}
loss = {k: row_loss(yva, Pr) for k, (_, Pr) in fits.items()}
loss.update({f"{k}_seed1": row_loss(yva, Pr) for k, (_, Pr) in zip(SEED1, out[len(ABL):])})
del out, Xf1
check = {"refit_val_logloss": abl_m["all"]["logloss"],
         "model_json_val_logloss": mj["tuned_train_only"]["val"]["logloss"]}
check["abs_diff"] = abs(check["refit_val_logloss"] - check["model_json_val_logloss"])
assert len(abl_cols["all"]) == len(FEATS) and check["abs_diff"] < 1e-5, check  # same sample + settings as 04
assert abs(loss["all"].mean() - abl_m["all"]["logloss"]) < 1e-9
del fits
lap("ablation: " + ", ".join(f"{k} {m['logloss']:.5f}" for k, m in abl_m.items()))


def gain(a, b, mask=None):
    """Mean per-review log-loss reduction from model a to model b (positive = b better), with a 95% CI from
    user-clustered standard errors (reviews by one user are not independent)."""
    mask = np.ones(len(yva), bool) if mask is None else mask
    d = loss[a][mask] - loss[b][mask]
    se = np.sqrt((pd.Series(d - d.mean()).groupby(users[mask]).sum() ** 2).sum()) / len(d)
    # two-way (user and restaurant) clustering: V_user + V_restaurant - V_(user, restaurant) pair
    u, r = users[mask], biz[mask]
    v = [(pd.Series(d - d.mean()).groupby(k).sum() ** 2).sum() for k in (u, r, [u, r])]
    se2 = np.sqrt(v[0] + v[1] - v[2]) / len(d)
    return {"from": a, "to": b, "logloss_reduction": d.mean(), "ci95": [d.mean() - 1.96 * se, d.mean() + 1.96 * se],
            "se_user_clustered": se, "ci95_two_way": [d.mean() - 1.96 * se2, d.mean() + 1.96 * se2],
            "se_two_way_clustered": se2, "n_reviews": int(mask.sum()), "share_of_val": mask.mean()}


hist = Xva[:, col["u_no_hist"]] == 0
prior_ll, comb_ll = base["class_prior"]["val"]["logloss"], base["combination"]["val"]["logloss"]
steps = {"add_restaurant_to_user": gain("user", "user_restaurant"),
         "add_user_to_restaurant": gain("restaurant", "user_restaurant"),
         "add_user_x_restaurant": gain("user_restaurant", "all"),
         "add_user_x_restaurant_users_with_history": gain("user_restaurant", "all", hist),
         "add_user_x_restaurant_users_without_history": gain("user_restaurant", "all", ~hist)}
ux = steps["add_user_x_restaurant"]
ablation = {
    "notes": {
        "fit": f"each model is clone(tuned_train_only) refit on the same n* = {mj['n_star']:,}-row stratified train "
               "sample (common.stratified_sample(train, n_star)) using only its groups' columns; scored on all val",
        "groups": "results/feature_groups.json: user, restaurant, user_x_restaurant",
        "steps": "logloss_reduction = mean per-review val log loss of 'from' minus that of 'to' (positive = 'to' "
                 "better); ci95 = +-1.96 user-clustered standard errors; ci95_two_way = +-1.96 standard errors "
                 "clustered by user and by restaurant (Cameron-Gelbach-Miller)",
        "ci_scope": "the CIs are conditional on the fitted models: they cover the sampling of val reviews only, "
                    "not a refit on another train sample (fit_sample_variability shows one such refit)",
        "history": "users with / without history = val reviews with u_no_hist = 0 / 1 (no earlier review by the "
                   "user); without history every user x restaurant column is an imputed constant",
        "references": "class prior and combination (user-mean bin x restaurant-mean bin) baselines from "
                      "results/baselines.json, fit on train"},
    "fit_rows": mj["n_star"],
    "hyperparameters": {k: mj["hyperparameters"][k] for k in ("alpha", "penalty", "class_weight")},
    "class_weight_values": mj["class_weight_values"]["tuned_train_only"],
    "models": {k: {"label": ABL[k][0], "groups": ABL[k][1], "n_features": len(abl_cols[k]),
                   **{m: abl_m[k][m] for m in ("logloss", "accuracy", "mae", "recall", "n_iter")}} for k in ABL},
    "reference_val_logloss": {"class_prior": prior_ll, "combination_baseline": comb_ll},
    "steps": steps,
    "fit_sample_variability": {  # same recipe, stratified_sample seed 1 instead of 0
        "fit_seed": SEED + 1,
        "share_of_rows_also_in_seed0_sample": len(np.intersect1d(fit_idx, fit1_idx)) / len(fit_idx),
        "add_user_x_restaurant": gain("user_restaurant_seed1", "all_seed1")},
    "user_x_restaurant_share_of_gain_over_class_prior": ux["logloss_reduction"] / (prior_ll - abl_m["all"]["logloss"]),
    "user_x_restaurant_change": {  # all minus user_restaurant (accuracy, mae); reduction relative to user_restaurant
        "relative_logloss_reduction": ux["logloss_reduction"] / abl_m["user_restaurant"]["logloss"],
        **{m: abl_m["all"][m] - abl_m["user_restaurant"][m] for m in ("accuracy", "mae")}},
    "check_all_equals_tuned_model": check,
}
(RES / "ablation.json").write_text(json.dumps(ablation, indent=1))

# 2. Grouped permutation importance ----------------------------------------------------------------------
pre = lambda *p: [c for c in FEATS if c.startswith(p)]
SEM = {  # id: (label, columns); correlated columns share a group (the u x r means and counts are shrunk toward
    # the user's overall mean and count: u_mean ~ ux_price_mean r = 0.99, u_log_n ~ ux_cat_log_n 0.89)
    "user_rating_history": ("User rating history\nincl. u×r means",
                            ["u_mean", "u_std", "u_p1", "u_p5", "ux_cat_mean", "ux_price_mean"]),
    "user_activity": ("User activity\nincl. u×r counts",
                      ["u_log_n", "u_years", "u_elite_n", "u_no_hist", "ux_cat_log_n", "ux_price_log_n"]),
    "restaurant_rating_history": ("Restaurant rating history", ["r_mean", "r_std"]),
    "restaurant_popularity": ("Restaurant popularity", ["r_log_n", "r_log_checkins", "r_no_hist"]),
    "price": ("Price level", pre("r_price_")),
    "attributes": ("Attributes", pre("r_NoiseLevel_", "r_Alcohol_", "r_RestaurantsTakeOut", "r_RestaurantsDelivery",
                                     "r_OutdoorSeating", "r_GoodForKids", "r_RestaurantsReservations")),
    "category_tags": ("Category tags", pre("r_tag_")),
    "state": ("State", pre("r_state_")),
    "ux_distance": ("Distance from user's\nusual area", ["ux_log_dist"]),  # its no-history flag would equal u_no_hist
}
named = [c for _, cs in SEM.values() for c in cs]
assert sorted(named) == sorted(FEATS), set(FEATS) ^ set(named)  # every model column in exactly one group
block_of = {c: g for g, cs in GROUPS.items() for c in cs}
# Blocks as whole groups: user and u x r together (the u x r means/counts are near-copies of user columns), so the
# u x r block's own value is the ablation's add_user_x_restaurant gain, not a permutation.
BLK = {"restaurant": ("All restaurant features", GROUPS["restaurant"]),
       "user+user_x_restaurant": ("All user and user × restaurant features",
                                  GROUPS["user"] + GROUPS["user_x_restaurant"])}
LEVELS = [("semantic", g, lab, cs) for g, (lab, cs) in SEM.items()] + [
    ("block", g, lab, [c for c in cs if c in col]) for g, (lab, cs) in BLK.items()]
sub = np.sort(np.random.default_rng(SEED).choice(len(yva), PERM_ROWS, replace=False))
Xs, ys = Xva[sub], yva[sub]
with np.errstate(invalid="ignore", divide="ignore"):  # a column constant on the subset has no correlation
    R = np.nan_to_num(np.corrcoef(Xs.T.astype(np.float64)))
cross_r = {}
for lev in ("semantic", "block"):  # the largest |r| between two columns in different groups, per level
    gid = np.full(len(FEATS), -1)
    for i, L in enumerate(L for L in LEVELS if L[0] == lev):
        gid[[col[c] for c in L[3]]] = i
    assert (gid >= 0).all(), lev  # each level covers every model column
    A = np.abs(R) * (gid[:, None] != gid[None, :])
    i, j = np.unravel_index(A.argmax(), A.shape)
    cross_r[lev] = {"max_abs_r": float(A[i, j]), "r": float(R[i, j]), "columns": [FEATS[i], FEATS[j]]}
    assert A[i, j] <= MAX_CROSS_R, (lev, cross_r[lev])  # correlated columns are permuted together
lap(f"largest cross-group |r| on the permutation subset: {cross_r}")
base_m = metrics(ys, tuned.predict_proba(Xs))


def permuted(i, r, cs):
    """Scores after permuting the rows of columns cs together (seeded by group and repeat)."""
    j = [col[c] for c in cs]
    Xp = Xs.copy()
    Xp[:, j] = Xs[np.ix_(np.random.default_rng([SEED, i, r]).permutation(len(ys)), j)]
    m = metrics(ys, tuned.predict_proba(Xp))
    return m["logloss"] - base_m["logloss"], m["mae"] - base_m["mae"]


res = Parallel(n_jobs=3, prefer="threads")(delayed(permuted)(i, r, L[3]) for i, L in enumerate(LEVELS)
                                            for r in range(REPEATS))
res = np.array(res).reshape(len(LEVELS), REPEATS, 2)
imp = pd.DataFrame([{"level": lev, "group": g, "label": lab.replace("\n", " "),
                     "block": "+".join(sorted({block_of[c] for c in cs})), "n_columns": len(cs),
                     "logloss_increase_mean": res[i, :, 0].mean(), "logloss_increase_sd": res[i, :, 0].std(ddof=1),
                     "mae_increase_mean": res[i, :, 1].mean(), "columns": ";".join(cs)}
                    for i, (lev, g, lab, cs) in enumerate(LEVELS)])
imp["rank"] = imp.groupby("level").logloss_increase_mean.rank(ascending=False).astype(int)
imp["base_logloss"], imp["n_rows"], imp["repeats"] = base_m["logloss"], PERM_ROWS, REPEATS
imp = imp.sort_values(["level", "rank"], ascending=[False, True])
imp.to_csv(RES / "importance.csv", index=False)
lap("permutation importance:\n" + imp.drop(columns="columns").to_string(index=False))

# 3. Coefficients of the final model (standardized features) ------------------------------------------
lr = final[-1]
assert list(lr.classes_) == STARS and list(tuned[-1].classes_) == STARS
contrast = lambda m: dict(zip(FEATS, (m[-1].coef_[4] - m[-1].coef_[0]).tolist()))  # class 5 minus class 1
cf, ct = contrast(final), contrast(tuned)
both = hist & (Xva[:, col["r_no_hist"]] == 0)
KEY = {  # feature: (label, expected sign of the 5-vs-1 contrast; 0 = no a-priori expectation)
    "u_mean": ("User past mean stars", 1), "r_mean": ("Restaurant past mean stars", 1),
    "ux_cat_mean": ("User past mean, same-category restaurants", 1),
    "ux_price_mean": ("User past mean, same price level", 1),
    "u_p1": ("User share of 1-star reviews", -1), "u_p5": ("User share of 5-star reviews", 1),
    "ux_log_dist": ("log(1 + km) from user's past-restaurant centroid", 0),
    "u_log_n": ("log(1 + user's past review count)", 0)}  # moves mass from 1 star to the middle stars
BLOCK = SEM["user_rating_history"][1]  # strongly collinear (see 04 notes); permuted together in section 2
key = {}
for c, (lab, s) in KEY.items():
    key[c] = {"label": lab, "expected_sign": s, "contrast_5_minus_1": cf[c], "contrast_tuned_train_only": ct[c],
              "sign_matches_intuition": None if s == 0 else bool(np.sign(cf[c]) == s),
              "same_sign_in_tuned_model": bool(np.sign(cf[c]) == np.sign(ct[c])),
              "in_user_history_block": c in BLOCK,
              "marginal_corr_with_stars_val": float(np.corrcoef(Xva[both, col[c]], yva[both])[0, 1]),
              "coef_by_class": lr.coef_[:, col[c]].tolist()}

# Joint effect of the user rating-history block: a fixed set of val reviews (users with history) gets the
# whole block from random reviews of each u_mean decile; everything else stays the review's own.
rng = np.random.default_rng(SEED)
h_idx = np.flatnonzero(hist)
rec = np.sort(rng.choice(h_idx, SWAP_ROWS, replace=False))
dec = pd.qcut(pd.Series(Xva[h_idx, col["u_mean"]]).rank(method="first"), 10, labels=False).to_numpy()
jb = [col[c] for c in BLOCK]
E = lambda Pr: Pr @ np.array(STARS, float)
own = final.predict_proba(Xva[rec])
rows = []
for d in range(10):
    pool = h_idx[dec == d]
    Xc = Xva[rec].copy()
    Xc[:, jb] = Xva[np.ix_(rng.choice(pool, SWAP_ROWS), jb)]
    Pr = final.predict_proba(Xc)
    um = Xva[pool, col["u_mean"]]
    rows.append({"decile": d + 1, "u_mean_min": float(um.min()), "u_mean_max": float(um.max()),
                 "u_mean_mean": float(um.mean()), "actual_mean_stars": float(yva[pool].mean()),
                 "pred_expected_stars": float(E(Pr).mean()), "pred_p5": float(Pr[:, 4].mean()),
                 "pred_p1": float(Pr[:, 0].mean())})
dj = pd.DataFrame(rows)
diffs = np.diff(dj.pred_expected_stars)
joint = {f"{k}_decile_{d}": float(dj[k].iloc[i])
         for k in ("pred_expected_stars", "pred_p5", "pred_p1", "actual_mean_stars") for d, i in ((1, 0), (10, -1))}
joint.update(pred_expected_stars_change=float(diffs.sum()), n_decile_steps_down=int((diffs < 0).sum()),
             largest_step_down=float(min(diffs.min(), 0)))
joint_pass = bool(diffs.sum() > 0 and joint["pred_p5_decile_10"] > joint["pred_p5_decile_1"]
                  and joint["pred_p1_decile_10"] < joint["pred_p1_decile_1"])
zero = [c for c, z in zip(FEATS, (lr.coef_ == 0).all(0)) if z]
dist = pd.qcut(pd.Series(Xva[h_idx, col["ux_log_dist"]]).rank(method="first"), 10, labels=False).to_numpy()
dist_dec = pd.Series(yva[h_idx]).groupby(dist).mean().round(4).tolist()  # val reviews by users with history
ln = lr.coef_[:, col["u_log_n"]]
lo, hi = STARS[ln.argmin()], STARS[ln.argmax()]
coefs = {
    "notes": {
        "model": "final model (refit on train + val sample); coefficients are per standardized feature (1 sd)",
        "contrast": "coef(class 5) - coef(class 1): positive pushes toward 5 stars, negative toward 1 star; "
                    "contrast_tuned_train_only = same for the train-only tuned model (a second fit of the same "
                    "settings)",
        "collinearity": "u_mean, u_std, u_p1, u_p5, ux_cat_mean and ux_price_mean are strongly collinear "
                        "(ux_*_mean are shrunk toward u_mean), so their individual coefficients are weakly "
                        "identified; their sign check is judged on the joint effect of the block",
        "corr_val_with_history": "Pearson correlations among the block's columns (in 'columns' order) on val "
                                 "reviews with user history",
        "joint_effect": f"{SWAP_ROWS:,} random val reviews by users with history get the whole block from random "
                        "val reviews of each u_mean decile (users with history); other features stay their own; "
                        "pred_* = mean over the reviews of the final model's E[stars], P(5 stars), P(1 star); "
                        "actual_mean_stars = mean true stars of the decile's own reviews",
        "marginal_corr": "Pearson correlation of the raw feature with stars on val reviews with user and restaurant "
                         "history",
        "ux_log_dist": "no a-priori sign (nearby favourites vs destination trips); not judged. "
                       "ux_log_dist_actual_mean_stars_by_decile = mean true stars of val reviews by users with "
                       "history, by distance decile (near to far): a U shape that one linear coefficient cannot show",
        "u_log_n": f"not judged (no a-priori sign). coef_by_class (1..5 stars) = {[round(float(x), 2) for x in ln]}: "
                   f"lowest for the {lo}-star class, highest for the {hi}-star class, so more past reviews mainly move "
                   f"probability from {lo}-star toward middle ratings. Its 5-vs-1 contrast "
                   f"({cf['u_log_n']:+.3f}) exceeds u_mean's ({cf['u_mean']:+.3f}), but u_log_n is collinear with "
                   + ", ".join(f"{c} (r = {R[col['u_log_n'], col[c]]:.2f})" for c in ("ux_cat_log_n", "ux_price_log_n",
                                                                                     "u_std"))
                   + " on the permutation subset, so like the rating-history block its single coefficient is weakly "
                     "identified"},
    "key_features": key,
    "user_history_block": {"columns": BLOCK,
                           "corr_val_with_history": np.corrcoef(Xva[np.ix_(h_idx, jb)].T).round(4).tolist(),
                           "by_donor_u_mean_decile": dj.to_dict("records"),
                           "own_block_expected_stars": float(E(own).mean()), "joint_effect": joint,
                           "sign_matches_intuition": joint_pass},
    "ux_log_dist_actual_mean_stars_by_decile": dist_dec,
    "sparsity": {"penalty": mj["hyperparameters"]["penalty"], "n_features": len(FEATS),
                 "zero_in_all_classes": len(zero), "dropped_features": zero[:10],
                 "note": "L2 was chosen, so no coefficient is exactly zero and L1 feature selection does not apply; "
                         "the L1 path is in results/tuning.csv (nonzero_features per alpha)"
                 if mj["hyperparameters"]["penalty"] == "L2" else "L1 was chosen: dropped_features = first 10 columns "
                                                                   "that are zero in every class"},
}
(RES / "coefficients.json").write_text(json.dumps(coefs, indent=1))
lap("coefficients:\n" + pd.DataFrame(key).T[["contrast_5_minus_1", "contrast_tuned_train_only",
                                              "sign_matches_intuition", "marginal_corr_with_stars_val"]].to_string()
    + "\njoint effect of the user rating-history block:\n" + dj.round(4).to_string(index=False))

# 4. Summary of the numbers a report would cite -----------------------------------------------------------
sem = imp[imp.level == "semantic"]
alone = [c for c in KEY if KEY[c][1] and c not in BLOCK]
summary = {
    "val_logloss": {"class_prior": prior_ll, "combination_baseline": comb_ll, **{k: abl_m[k]["logloss"] for k in ABL}},
    "logloss_reduction": {k: {"value": v["logloss_reduction"], "ci95": v["ci95"], "ci95_two_way": v["ci95_two_way"]}
                          for k, v in steps.items()},
    "user_x_restaurant_gain_measurable": bool(ux["ci95"][0] > 0),
    "user_x_restaurant_gain_rule": "measurable = the 95% user-clustered CI of the val log-loss reduction excludes 0",
    "user_x_restaurant_gain_size": {
        "equivalence_tolerance_nats": TOL_N, "gain_over_tolerance": ux["logloss_reduction"] / TOL_N,
        "below_tolerance": bool(ux["logloss_reduction"] < TOL_N),
        "gain_other_fit_sample": ablation["fit_sample_variability"]["add_user_x_restaurant"]["logloss_reduction"],
        "note": f"measurable is not the same as large: the gain is below the {TOL_N} val log-loss tolerance that "
                "04_model.py uses to call two fits equivalent (choice of n*), so it is practically negligible"},
    "user_x_restaurant_share_of_gain_over_class_prior": ablation["user_x_restaurant_share_of_gain_over_class_prior"],
    "user_x_restaurant_change": ablation["user_x_restaurant_change"],
    "val_accuracy": {k: abl_m[k]["accuracy"] for k in ABL}, "val_mae": {k: abl_m[k]["mae"] for k in ABL},
    "top3_groups": [{"group": r.group, "label": r.label, "logloss_increase": r.logloss_increase_mean,
                     "sd": r.logloss_increase_sd} for r in sem.head(3).itertuples()],
    "block_importance": {r.group: r.logloss_increase_mean for r in imp[imp.level == "block"].itertuples()},
    "importance_notes": {
        "grouping": f"columns correlated above |r| = {MAX_CROSS_R} on the permutation subset share a group "
                    "(asserted; max_cross_group_abs_r): the u x r means are near-copies of u_mean and sit in "
                    "'User rating history', the u x r counts sit in 'User activity'",
        "user_x_restaurant": "the u x r block is not permuted on its own (it would move near-copies of user "
                             "columns apart); its unique value is the ablation's add_user_x_restaurant gain. "
                             "Block contrast: restaurant vs user + u x r",
        "flags": "u_no_hist and r_no_hist flag imputed blocks (1 = no earlier review: the user's or restaurant's "
                 "history columns, and the user's ux_log_dist, hold imputed constants). The flags sit in 'User "
                 "activity' and 'Restaurant popularity', the rating histories in the two rating-history groups and "
                 "ux_log_dist in 'Distance from user's usual area', so permuting either side creates rows the model "
                 "never saw (a no-history flag with a real history, or imputed constants without the flag); the "
                 "importances of these five groups include that off-data effect"},
    "max_cross_group_abs_r": cross_r,
    "sign_check": {
        "pass": [c for c in alone if key[c]["sign_matches_intuition"]]
                + (["user_history_block_joint"] if joint_pass else []),
        "fail": [c for c in alone if not key[c]["sign_matches_intuition"]]
                + ([] if joint_pass else ["user_history_block_joint"]),
        "not_judged": [c for c in KEY if not KEY[c][1]],
        "block_members_individual_sign_matches": {c: key[c]["sign_matches_intuition"] for c in KEY if c in BLOCK}},
    "joint_effect_user_history_block": joint,
}
(RES / "importance_summary.json").write_text(json.dumps(summary, indent=1))
lap(json.dumps({k: summary[k] for k in ("logloss_reduction", "user_x_restaurant_gain_measurable", "sign_check")},
               indent=1))

# Figures -----------------------------------------------------------------------------------------------
REF = dict(color=INK2, lw=1.1, ls=(0, (4, 2.7)))  # reference line, as in 04_model.py

# Ablation: zero-based bars = val log-loss reduction vs the class prior (the no-feature model); the tuned model
# highlighted and the other feature sets grey, as in fig_model_vs_baselines; dashed line = combination baseline.
order = ["restaurant", "user", "user_restaurant", "all"]
names = ["Restaurant only", "User only", "User + restaurant", "User + restaurant\n+ user × restaurant"]
red, comb_red = prior_ll - np.array([abl_m[k]["logloss"] for k in order]), prior_ll - comb_ll
y = np.arange(len(order))[::-1]
fig, ax = plt.subplots(figsize=(HALF, 2.0))
bars = ax.barh(y, red, 0.55, color=[AXIS] * (len(order) - 1) + [CAT[0]])
ax.axvline(comb_red, **REF)
ax.bar_label(bars, [f"{r:.4f}" for r in red], padding=3, color=INK,  # white box: interrupts the reference line
             bbox=dict(fc="white", ec="none", pad=0.5))
ax.annotate(f"combination\nbaseline {comb_red:.3f}", (comb_red, 1), xycoords=("data", "axes fraction"),
            xytext=(-3, 0), textcoords="offset points", ha="right", va="top", color=INK2, linespacing=1.1)
ax.set_yticks(y, names)
ax.set_ylim(-0.5, len(order) + 0.35)  # headroom for the reference-line label
ax.set_xlim(0, red.max() * 1.25)
ax.grid(False), ax.spines.bottom.set_visible(True)
ax.set(xlabel="Reduction in validation log loss\nvs class prior (nats)")
fig.savefig(FIG / "fig_ablation.pdf")

# Importance: semantic groups, sorted, coloured by feature block, +-1 sd over the permutations.
BCOL = {"user+user_x_restaurant": CAT[0], "restaurant": CAT[1], "user_x_restaurant": CAT[2]}
s = sem.iloc[::-1]
y = np.arange(len(s))
fig, ax = plt.subplots(figsize=(HALF, 2.9))  # rows tall enough for the two-line labels
ax.barh(y, s.logloss_increase_mean, 0.62, xerr=s.logloss_increase_sd, color=[BCOL[b] for b in s.block],
        error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=1.5, capthick=0.8))
for yi, m, sd in zip(y, s.logloss_increase_mean, s.logloss_increase_sd):
    ax.annotate(f"{m:.4f}", (max(m, 0) + sd, yi), xytext=(3, 0), textcoords="offset points", va="center", color=INK)
ax.set_yticks(y, [SEM[g][0] for g in s.group])
ax.set_xlim(min(0, s.logloss_increase_mean.min()), s.logloss_increase_mean.max() * 1.3)
ax.grid(axis="x"), ax.grid(axis="y", visible=False)
ax.axvline(0, color=AXIS, lw=0.6)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in BCOL.values()],
          ["User (incl. u×r)", "Restaurant", "User × restaurant (u×r)"], title="Feature block", loc="lower right",
          title_fontsize=7.5, alignment="left")
ax.set(xlabel=f"Increase in validation log loss when\nthe group is permuted (mean ± sd of {REPEATS})")
fig.savefig(FIG / "fig_importance.pdf")
lap("figures written")
